
from flask import Flask, jsonify, request
from flask_cors import CORS
from flask_jwt_extended import (
    JWTManager,
    create_access_token,
    jwt_required,
    get_jwt_identity
)
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import timedelta, date
from sqlalchemy import text, inspect
import os

from models import db, User, ScreeningProfile, Screening, ScreeningAnswer


# =====================================
# FLASK CONFIGURATION
# =====================================

app = Flask(__name__)

database_url = os.environ.get("DATABASE_URL")

if database_url:
    if database_url.startswith("postgres://"):
        database_url = database_url.replace(
            "postgres://", "postgresql://", 1
        )
    app.config["SQLALCHEMY_DATABASE_URI"] = database_url
else:
    app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///auticare.db"

app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

app.config["JWT_SECRET_KEY"] = os.environ.get(
    "JWT_SECRET_KEY",
    "auticare-development-secret-key-2026-123456789"
)

if os.environ.get("RENDER") and not os.environ.get("JWT_SECRET_KEY"):
    raise RuntimeError("JWT_SECRET_KEY must be set in production.")

app.config["JWT_ACCESS_TOKEN_EXPIRES"] = timedelta(hours=2)

frontend_url = os.environ.get("FRONTEND_URL")

if frontend_url:
    CORS(app, resources={r"/api/*": {"origins": frontend_url}})
else:
    CORS(app)
db.init_app(app)
jwt = JWTManager(app)


# =====================================
# DATABASE MIGRATION
# =====================================

def migrate_database():
    """
    Add ml_prediction to an existing screenings table
    without deleting existing records.
    """

    inspector = inspect(db.engine)

    if "screenings" not in inspector.get_table_names():
        return

    columns = [
        column["name"]
        for column in inspector.get_columns("screenings")
    ]

    if "ml_prediction" not in columns:
        db.session.execute(
            text(
                "ALTER TABLE screenings "
                "ADD COLUMN ml_prediction VARCHAR(20)"
            )
        )
        db.session.commit()

        app.logger.info(
            "Added ml_prediction column to screenings table."
        )


with app.app_context():
    db.create_all()
    migrate_database()


# =====================================
# HELPER: SCREENING SERIALIZATION
# =====================================

def screening_to_dict(screening):

    return {
        "id": screening.id,
        "profile_id": screening.profile_id,
        "age_group": screening.age_group,
        "questionnaire_type": screening.questionnaire_type,
        "screening_score": screening.screening_score,
        "screening_result": screening.screening_result,
        "ml_prediction": screening.ml_prediction,
        "created_at": (
            screening.created_at.isoformat()
            if screening.created_at else None
        )
    }


# =====================================
# HOME
# =====================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "project": "AUTICARE",
        "message": "Backend is running successfully!"
    })


# =====================================
# HEALTH CHECK
# =====================================

@app.route("/api/health", methods=["GET"])
def health():

    return jsonify({
        "status": "success",
        "message": "AUTICARE API is working"
    })


# =====================================
# REGISTER
# =====================================

@app.route("/api/register", methods=["POST"])
def register():

    data = request.get_json(silent=True) or {}

    name = data.get("name")
    email = data.get("email")
    password = data.get("password")

    if not all(
        isinstance(value, str) and value.strip()
        for value in [name, email, password]
    ):
        return jsonify({
            "status": "error",
            "message": "All fields are required"
        }), 400

    name = name.strip()
    email = email.strip().lower()

    if len(password) < 8:
        return jsonify({
            "status": "error",
            "message": "Password must contain at least 8 characters"
        }), 400

    if User.query.filter_by(email=email).first():
        return jsonify({
            "status": "error",
            "message": "Email already registered"
        }), 409

    user = User(
        name=name,
        email=email,
        password=generate_password_hash(password)
    )

    db.session.add(user)
    db.session.commit()

    return jsonify({
        "status": "success",
        "message": "Registration successful"
    }), 201


# =====================================
# LOGIN
# =====================================

@app.route("/api/login", methods=["POST"])
def login():

    data = request.get_json(silent=True) or {}

    email = data.get("email")
    password = data.get("password")

    if not isinstance(email, str) or not isinstance(password, str):
        return jsonify({
            "status": "error",
            "message": "Email and password are required"
        }), 400

    email = email.strip().lower()

    user = User.query.filter_by(email=email).first()

    if not user or not check_password_hash(user.password, password):
        return jsonify({
            "status": "error",
            "message": "Invalid email or password"
        }), 401

    token = create_access_token(identity=str(user.id))

    return jsonify({
        "status": "success",
        "message": "Login successful",
        "access_token": token,
        "user": {
            "id": user.id,
            "name": user.name,
            "email": user.email
        }
    }), 200


# =====================================
# CURRENT USER PROFILE
# =====================================

@app.route("/api/profile", methods=["GET"])
@jwt_required()
def profile():

    user_id = int(get_jwt_identity())
    user = db.session.get(User, user_id)

    if not user:
        return jsonify({
            "status": "error",
            "message": "User not found"
        }), 404

    return jsonify({
        "status": "success",
        "user": {
            "id": user.id,
            "name": user.name,
            "email": user.email
        }
    }), 200


# =====================================
# CREATE SCREENING PROFILE
# =====================================

@app.route("/api/profiles", methods=["POST"])
@jwt_required()
def create_profile():

    user_id = int(get_jwt_identity())
    data = request.get_json(silent=True) or {}

    name = data.get("name")
    date_of_birth = data.get("date_of_birth")

    if not isinstance(name, str) or not name.strip():
        return jsonify({
            "status": "error",
            "message": "Profile name is required"
        }), 400

    dob = None

    if date_of_birth not in (None, ""):

        if not isinstance(date_of_birth, str):
            return jsonify({
                "status": "error",
                "message": "Date of birth must use YYYY-MM-DD format"
            }), 400

        try:
            dob = date.fromisoformat(date_of_birth)
        except ValueError:
            return jsonify({
                "status": "error",
                "message": "Date of birth must use YYYY-MM-DD format"
            }), 400

    profile = ScreeningProfile(
        user_id=user_id,
        name=name.strip(),
        date_of_birth=dob
    )

    db.session.add(profile)
    db.session.commit()

    return jsonify({
        "status": "success",
        "message": "Screening profile created successfully",
        "profile": {
            "id": profile.id,
            "name": profile.name,
            "date_of_birth": (
                profile.date_of_birth.isoformat()
                if profile.date_of_birth else None
            )
        }
    }), 201


# =====================================
# GET ALL PROFILES
# =====================================

@app.route("/api/profiles", methods=["GET"])
@jwt_required()
def get_profiles():

    user_id = int(get_jwt_identity())

    profiles = ScreeningProfile.query.filter_by(
        user_id=user_id
    ).all()

    return jsonify({
        "status": "success",
        "profiles": [
            {
                "id": item.id,
                "name": item.name,
                "date_of_birth": (
                    item.date_of_birth.isoformat()
                    if item.date_of_birth else None
                )
            }
            for item in profiles
        ]
    }), 200


# =====================================
# GET ONE PROFILE
# =====================================

@app.route("/api/profiles/<int:profile_id>", methods=["GET"])
@jwt_required()
def get_profile(profile_id):

    user_id = int(get_jwt_identity())

    profile = ScreeningProfile.query.filter_by(
        id=profile_id,
        user_id=user_id
    ).first()

    if not profile:
        return jsonify({
            "status": "error",
            "message": "Screening profile not found"
        }), 404

    return jsonify({
        "status": "success",
        "profile": {
            "id": profile.id,
            "name": profile.name,
            "date_of_birth": (
                profile.date_of_birth.isoformat()
                if profile.date_of_birth else None
            )
        }
    }), 200


# =====================================
# UPDATE PROFILE
# =====================================

@app.route("/api/profiles/<int:profile_id>", methods=["PUT"])
@jwt_required()
def update_profile(profile_id):

    user_id = int(get_jwt_identity())

    profile = ScreeningProfile.query.filter_by(
        id=profile_id,
        user_id=user_id
    ).first()

    if not profile:
        return jsonify({
            "status": "error",
            "message": "Screening profile not found"
        }), 404

    data = request.get_json(silent=True) or {}

    if "name" in data:

        name = data["name"]

        if not isinstance(name, str) or not name.strip():
            return jsonify({
                "status": "error",
                "message": "Profile name cannot be empty"
            }), 400

        profile.name = name.strip()

    if "date_of_birth" in data:

        dob = data["date_of_birth"]

        if dob in (None, ""):
            profile.date_of_birth = None

        elif isinstance(dob, str):

            try:
                profile.date_of_birth = date.fromisoformat(dob)
            except ValueError:
                return jsonify({
                    "status": "error",
                    "message": "Date of birth must use YYYY-MM-DD format"
                }), 400

        else:
            return jsonify({
                "status": "error",
                "message": "Invalid date of birth"
            }), 400

    db.session.commit()

    return jsonify({
        "status": "success",
        "message": "Screening profile updated successfully"
    }), 200


# =====================================
# START SCREENING
# =====================================

@app.route("/api/screenings", methods=["POST"])
@jwt_required()
def start_screening():

    user_id = int(get_jwt_identity())
    data = request.get_json(silent=True) or {}

    profile_id = data.get("profile_id")
    age_group = data.get("age_group")
    questionnaire_type = data.get("questionnaire_type")

    if profile_id is None or not age_group or not questionnaire_type:
        return jsonify({
            "status": "error",
            "message": (
                "Profile ID, age group and questionnaire type are required"
            )
        }), 400

    try:
        if isinstance(profile_id, bool):
            raise ValueError

        profile_id = int(profile_id)

    except (ValueError, TypeError):
        return jsonify({
            "status": "error",
            "message": "Invalid profile ID"
        }), 400

    if not isinstance(age_group, str):
        return jsonify({
            "status": "error",
            "message": "Invalid age group"
        }), 400

    if not isinstance(questionnaire_type, str) or not questionnaire_type.strip():
        return jsonify({
            "status": "error",
            "message": "Invalid questionnaire type"
        }), 400

    age_group = age_group.strip().lower()

    if age_group not in ["child", "adolescent", "adult"]:
        return jsonify({
            "status": "error",
            "message": "Invalid age group"
        }), 400

    profile = ScreeningProfile.query.filter_by(
        id=profile_id,
        user_id=user_id
    ).first()

    if not profile:
        return jsonify({
            "status": "error",
            "message": "Screening profile not found"
        }), 404

    screening = Screening(
        profile_id=profile_id,
        age_group=age_group,
        questionnaire_type=questionnaire_type.strip()
    )

    db.session.add(screening)
    db.session.commit()

    return jsonify({
        "status": "success",
        "message": "Screening session created successfully",
        "screening": screening_to_dict(screening)
    }), 201


# =====================================
# SUBMIT ANSWERS + CALCULATE SCORE
# =====================================

@app.route("/api/screenings/<int:screening_id>/answers", methods=["POST"])
@jwt_required()
def submit_screening_answers(screening_id):

    user_id = int(get_jwt_identity())
    data = request.get_json(silent=True) or {}

    answers = data.get("answers")

    if not isinstance(answers, list) or not answers:
        return jsonify({
            "status": "error",
            "message": "Answers must be a non-empty list"
        }), 400

    if len(answers) > 10:
        return jsonify({
            "status": "error",
            "message": "A questionnaire can contain a maximum of 10 answers"
        }), 400

    screening = Screening.query.join(
        ScreeningProfile
    ).filter(
        Screening.id == screening_id,
        ScreeningProfile.user_id == user_id
    ).first()

    if not screening:
        return jsonify({
            "status": "error",
            "message": "Screening session not found"
        }), 404

    validated_answers = []
    used_question_numbers = set()

    allowed_answers = {
        "yes",
        "sometimes",
        "no",
        "prefer not to answer"
    }

    for item in answers:

        if not isinstance(item, dict):
            return jsonify({
                "status": "error",
                "message": "Each answer must be an object"
            }), 400

        question_number = item.get("question_number")
        question_text = item.get("question_text")
        answer = item.get("answer")

        if (
            not isinstance(question_number, int)
            or isinstance(question_number, bool)
            or question_number < 1
            or question_number > 10
        ):
            return jsonify({
                "status": "error",
                "message": "Question numbers must be between 1 and 10"
            }), 400

        if question_number in used_question_numbers:
            return jsonify({
                "status": "error",
                "message": "Duplicate question numbers are not allowed"
            }), 400

        used_question_numbers.add(question_number)

        if not isinstance(question_text, str) or not question_text.strip():
            return jsonify({
                "status": "error",
                "message": "Question text is required"
            }), 400

        if not isinstance(answer, str):
            return jsonify({
                "status": "error",
                "message": "Answer must be text"
            }), 400

        answer = answer.strip().lower()

        if answer not in allowed_answers:
            return jsonify({
                "status": "error",
                "message": (
                    "Answers must be Yes, Sometimes, No, "
                    "or Prefer not to answer"
                )
            }), 400

        validated_answers.append({
            "question_number": question_number,
            "question_text": question_text.strip(),
            "answer": answer
        })

    try:

        # Replace previous answers if this screening is submitted again.
        ScreeningAnswer.query.filter_by(
            screening_id=screening_id
        ).delete()

        for item in validated_answers:

            db.session.add(
                ScreeningAnswer(
                    screening_id=screening_id,
                    question_number=item["question_number"],
                    question_text=item["question_text"],
                    answer=item["answer"]
                )
            )

        # =================================
        # DEMONSTRATION SCORE
        # =================================

        score_values = {
            "yes": 1.0,
            "sometimes": 0.5,
            "no": 0.0
        }

        # Prefer not to answer is excluded.
        answered_values = [
            score_values[item["answer"]]
            for item in validated_answers
            if item["answer"] in score_values
        ]

        answered_count = len(answered_values)

        if answered_count > 0:

            screening.screening_score = round(
                sum(answered_values),
                1
            )

        else:

            screening.screening_score = None

        screening.screening_result = (
            "Demonstration questionnaire completed"
        )

        db.session.commit()

    except Exception:

        db.session.rollback()

        app.logger.exception(
            "Unable to save screening answers"
        )

        return jsonify({
            "status": "error",
            "message": "Unable to save screening answers"
        }), 500

    return jsonify({
        "status": "success",
        "message": "Screening answers and score saved successfully",
        "screening_id": screening_id,
        "answers_saved": len(validated_answers),
        "answered_questions": answered_count,
        "excluded_questions": len(validated_answers) - answered_count,
        "screening_score": screening.screening_score,
        "score_out_of": answered_count,
        "screening_result": screening.screening_result,
        "score_note": (
            "Educational demonstration score only. "
            "Not a validated autism screening or diagnostic measure."
        )
    }), 201


# =====================================
# GET SCREENING ANSWERS
# =====================================

@app.route("/api/screenings/<int:screening_id>/answers", methods=["GET"])
@jwt_required()
def get_screening_answers(screening_id):

    user_id = int(get_jwt_identity())

    screening = Screening.query.join(
        ScreeningProfile
    ).filter(
        Screening.id == screening_id,
        ScreeningProfile.user_id == user_id
    ).first()

    if not screening:
        return jsonify({
            "status": "error",
            "message": "Screening session not found"
        }), 404

    answers = ScreeningAnswer.query.filter_by(
        screening_id=screening_id
    ).order_by(
        ScreeningAnswer.question_number
    ).all()

    return jsonify({
        "status": "success",
        "screening_id": screening_id,
        "answers": [
            {
                "id": answer.id,
                "question_number": answer.question_number,
                "question_text": answer.question_text,
                "answer": answer.answer
            }
            for answer in answers
        ]
    }), 200


# =====================================
# SCREENING HISTORY
# =====================================

@app.route("/api/profiles/<int:profile_id>/screenings", methods=["GET"])
@jwt_required()
def get_screening_history(profile_id):

    user_id = int(get_jwt_identity())

    profile = ScreeningProfile.query.filter_by(
        id=profile_id,
        user_id=user_id
    ).first()

    if not profile:
        return jsonify({
            "status": "error",
            "message": "Screening profile not found"
        }), 404

    screenings = Screening.query.filter_by(
        profile_id=profile_id
    ).order_by(
        Screening.created_at.desc(),
        Screening.id.desc()
    ).all()

    return jsonify({
        "status": "success",
        "profile": {
            "id": profile.id,
            "name": profile.name
        },
        "total_screenings": len(screenings),
        "screenings": [
            screening_to_dict(item)
            for item in screenings
        ]
    }), 200


# =====================================
# SINGLE SCREENING DETAILS
# =====================================

@app.route("/api/screenings/<int:screening_id>", methods=["GET"])
@jwt_required()
def get_screening_details(screening_id):

    user_id = int(get_jwt_identity())

    screening = Screening.query.join(
        ScreeningProfile
    ).filter(
        Screening.id == screening_id,
        ScreeningProfile.user_id == user_id
    ).first()

    if not screening:
        return jsonify({
            "status": "error",
            "message": "Screening session not found"
        }), 404

    answers = ScreeningAnswer.query.filter_by(
        screening_id=screening_id
    ).order_by(
        ScreeningAnswer.question_number
    ).all()

    return jsonify({
        "status": "success",
        "screening": {
            **screening_to_dict(screening),
            "profile_name": screening.profile.name
        },
        "answers": [
            {
                "question_number": answer.question_number,
                "question_text": answer.question_text,
                "answer": answer.answer
            }
            for answer in answers
        ]
    }), 200


# =====================================
# OLD AI MODEL ENDPOINT
# =====================================

@app.route("/api/predict", methods=["POST"])
@jwt_required()
def predict():

    return jsonify({
        "status": "unavailable",
        "message": (
            "The previous A1-A10 model has been disconnected. "
            "It cannot safely interpret the new age-specific questionnaire. "
            "A redesigned and appropriately evaluated model is required."
        ),
        "prediction": None,
        "disclaimer": (
            "AUTICARE does not provide an autism diagnosis."
        )
    }), 410


# =====================================
# RUN APPLICATION
# =====================================

if __name__ == "__main__":
    app.run(debug=True)

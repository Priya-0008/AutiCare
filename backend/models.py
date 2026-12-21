
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

db = SQLAlchemy()


class User(db.Model):
    __tablename__ = "user"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)

    profiles = db.relationship(
        "ScreeningProfile",
        backref="user",
        lazy=True,
        cascade="all, delete-orphan"
    )


class ScreeningProfile(db.Model):
    __tablename__ = "screening_profiles"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id"),
        nullable=False
    )
    name = db.Column(db.String(100), nullable=False)
    date_of_birth = db.Column(db.Date, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Screening(db.Model):
    __tablename__ = "screenings"

    id = db.Column(db.Integer, primary_key=True)

    profile_id = db.Column(
        db.Integer,
        db.ForeignKey("screening_profiles.id"),
        nullable=False
    )

    age_group = db.Column(db.String(30), nullable=False)
    questionnaire_type = db.Column(db.String(100), nullable=False)

    screening_score = db.Column(db.Float, nullable=True)
    screening_result = db.Column(db.String(100), nullable=True)

    # Separate field for the experimental machine-learning output.
    ml_prediction = db.Column(db.String(20), nullable=True)

    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    profile = db.relationship(
        "ScreeningProfile",
        backref="screenings",
        lazy=True
    )


class ScreeningAnswer(db.Model):
    __tablename__ = "screening_answers"

    id = db.Column(db.Integer, primary_key=True)

    screening_id = db.Column(
        db.Integer,
        db.ForeignKey("screenings.id"),
        nullable=False
    )

    question_number = db.Column(db.Integer, nullable=False)
    question_text = db.Column(db.Text, nullable=False)
    answer = db.Column(db.String(255), nullable=False)

    screening = db.relationship(
        "Screening",
        backref="answers"
    )

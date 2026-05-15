"""Teacher model integrations — Ollama, multi-teacher ensembling."""

from synthetic_data_generator.teachers.ollama import OllamaTeacher
from synthetic_data_generator.teachers.ensemble import TeacherEnsemble

__all__ = ["OllamaTeacher", "TeacherEnsemble"]

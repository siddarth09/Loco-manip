"""Filesystem roots used by the student package."""

from pathlib import Path

STUDENT_ROOT = Path(__file__).resolve().parents[1]
SYSTEM1_ROOT = STUDENT_ROOT.parent
CONFIG_DIR = STUDENT_ROOT / "student" / "config"
LOG_ROOT = STUDENT_ROOT / "logs"

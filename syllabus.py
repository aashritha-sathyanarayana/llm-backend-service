import json
from pathlib import Path

SYLLABUS_FILE = Path(__file__).parent / "syllabus.json"


def load_syllabus():
    with open(SYLLABUS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def find_course(message: str):
    syllabus = load_syllabus()
    message_upper = message.upper()

    for course in syllabus["courses"]:
        code = course["code"].upper()
        name = course["name"].upper()

        if code in message_upper or name in message_upper:
            return course

    return None


def get_syllabus_answer(message: str):
    course = find_course(message)

    if not course:
        return None

    return (
        f"Course {course['code']} is {course['name']} "
        f"in the {course['college']} "
        f"{course['department']} syllabus. "
        f"It carries {course['credits']} credits "
        f"and is offered in Semester {course['semester']}."
    )
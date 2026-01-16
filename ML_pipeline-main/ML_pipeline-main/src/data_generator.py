import pandas as pd
import random
import numpy as np
import os

random.seed(42)
np.random.seed(42)

OUTPUT_DIR = "data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUM_STUDENTS = 300
programs = ["BS-AI", "BS-CS", "BS-SE"]

rows = []

for i in range(NUM_STUDENTS):
    attendance = round(random.uniform(50, 95), 2)
    gpa = round(random.uniform(1.5, 4.0), 2)

    quizzes = [random.randint(0, 10) for _ in range(3)]
    assignments = [random.randint(5, 15) for _ in range(2)]
    midterm = random.randint(10, 40)

    internal_score = sum(quizzes) + sum(assignments) + midterm

    if attendance >= 75 and gpa >= 3.0 and internal_score >= 70:
        result = "Pass"
    elif attendance >= 60 and gpa >= 2.2:
        result = "Probation"
    else:
        result = "Fail"

    rows.append([
        f"IU-{1000+i}",
        random.choice(programs),
        random.randint(1, 8),
        attendance,
        quizzes[0], quizzes[1], quizzes[2],
        assignments[0], assignments[1],
        midterm,
        gpa,
        result
    ])

columns = [
    "student_id",
    "program",
    "semester",
    "attendance_percentage",
    "quiz_1", "quiz_2", "quiz_3",
    "assignment_1", "assignment_2",
    "midterm_marks",
    "previous_gpa",
    "final_result"
]

df = pd.DataFrame(rows, columns=columns)
df.to_csv(f"{OUTPUT_DIR}/student_data.csv", index=False)

print("✅ Dataset generated at data/student_data.csv")

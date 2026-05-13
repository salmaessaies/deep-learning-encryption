import pandas as pd
import random
import string

# Load original dataset
data = pd.read_csv("dataset/spam.csv", encoding="latin-1")

# Keep same columns as your spam.csv
data = data[["v1", "v2"]]

def random_code(length=6):
    return "".join(random.choice(string.digits) for _ in range(length))

def random_password(length=10):
    chars = string.ascii_letters + string.digits + "@#$"
    return "".join(random.choice(chars) for _ in range(length))

new_rows = []

for _ in range(300):
    code = random_code(6)
    pwd = random_password(10)

    new_rows.append(["ham", f"your verification code is {code}"])
    new_rows.append(["ham", f"your code is {code}"])
    new_rows.append(["ham", f"your otp code is {code}"])
    new_rows.append(["ham", f"your password is {pwd}"])
    new_rows.append(["ham", f"your new password is {pwd}"])
    new_rows.append(["ham", f"temporary password is {pwd}"])

extra_data = pd.DataFrame(new_rows, columns=["v1", "v2"])

# Combine old + new data
final_data = pd.concat([data, extra_data], ignore_index=True)

# Save new dataset
final_data.to_csv("dataset/spam_augmented.csv", index=False, encoding="latin-1")

print("✅ New dataset created: dataset/spam_augmented.csv")
print("Old size:", len(data))
print("New size:", len(final_data))
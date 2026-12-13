
from database import get_db_connection
from werkzeug.security import generate_password_hash
from getpass import getpass


def create_admin():

    full_name = input("Enter admin name: ").strip()
    email = input("Enter admin email: ").strip().lower()
    password = getpass("Enter admin password: ")
    confirm_password = getpass("Confirm admin password: ")

    if not full_name or not email or not password:
        print("All fields are required.")
        return

    if "@" not in email:
        print("Enter a valid email address.")
        return

    if len(password) < 12:
        print("Password must contain at least 12 characters.")
        return

    if password != confirm_password:
        print("Passwords do not match.")
        return

    conn = get_db_connection()

    existing_user = conn.execute(
        "SELECT id FROM users WHERE email = ?",
        (email,)
    ).fetchone()

    if existing_user:
        print("This email is already registered.")
        conn.close()
        return

    # Securely hash the administrator password
    password_hash = generate_password_hash(password)

    conn.execute("""
        INSERT INTO users
        (full_name, email, password_hash, role, status)
        VALUES (?, ?, ?, ?, ?)
    """, (
        full_name,
        email,
        password_hash,
        "admin",
        "active"
    ))

    conn.commit()
    conn.close()

    print("Administrator account created successfully!")


if __name__ == "__main__":
    create_admin()

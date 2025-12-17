#text="Password Rules:\n- Minimum 6 characters\n- At least 1 uppercase letter\n- At least 1 lowercase letter\n- At least 1 number"
# FULL REBUILT WORKING TKINTER APP
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import sqlite3
import re

# ---------------------- DATABASE SETUP ----------------------
conn = sqlite3.connect("users.db")
c = conn.cursor()
c.execute("""
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY,
    role TEXT,
    password TEXT
)
""")
conn.commit()

# ---------------------- PASSWORD VALIDATION ----------------------
def valid_password(pw):
    if len(pw) < 6:
        return False
    if not re.search(r"[A-Z]", pw):
        return False
    if not re.search(r"[a-z]", pw):
        return False
    if not re.search(r"[0-9]", pw):
        return False
    return True

# ---------------------- ROOT WINDOW ----------------------
root = tk.Tk()
root.title("Bank Tool")
root.state('zoomed')
root.configure(bg="#0F4C75")

# ---------------------- FRAME SWITCHING ----------------------
frames = {}

def show(frame_name):
    for f in frames.values():
        f.pack_forget()
    frames[frame_name].pack(fill="both", expand=True)

# ---------------------- LOGIN PAGE ----------------------
login_frame = tk.Frame(root, bg="#0F4C75")
frames["login"] = login_frame

tk.Label(login_frame, text="Login", fg="white", bg="#0F4C75", font=("Arial", 32)).pack(pady=20)

login_user = tk.Entry(login_frame, font=("Arial", 16))
login_pass = tk.Entry(login_frame, show="*", font=("Arial", 16))

tk.Label(login_frame, text="Username", fg="white", bg="#0F4C75", font=("Arial", 16)).pack()
login_user.pack(pady=5)
tk.Label(login_frame, text="Password", fg="white", bg="#0F4C75", font=("Arial", 16)).pack()
login_pass.pack(pady=5)


def try_login():
    u = login_user.get().strip()
    p = login_pass.get().strip()

    # Fetch user by username only
    c.execute("SELECT username, role, password FROM users WHERE username=?", (u,))
    row = c.fetchone()

    if row is None:
        messagebox.showerror("Login Failed", "Username does not exist")
        return

    stored_password = row[2]

    # DEBUG SAFETY CHECK (can be removed later)
    # print(f"DEBUG → entered: '{p}' | stored: '{stored_password}'")

    if p == stored_password:
        show("main")
    else:
        messagebox.showerror("Login Failed", "Incorrect password")


tk.Button(login_frame, text="Login", font=("Arial", 16), command=try_login).pack(pady=10)
tk.Button(login_frame, text="Register", font=("Arial", 14), command=lambda: show("register")).pack(pady=5)
tk.Button(login_frame, text="Forgot Password", font=("Arial", 14), command=lambda: show("forgot")) .pack(pady=5)

# ---------------------- REGISTRATION PAGE ----------------------
register_frame = tk.Frame(root, bg="#0F4C75")
frames["register"] = register_frame

tk.Label(register_frame, text="Register", fg="white", bg="#0F4C75", font=("Arial", 32)).pack(pady=20)

roles = ["Senior Financial Advisor", "Data Analyst", "Product Manager", "Assistant Financial Advisor"]
role_box = ttk.Combobox(register_frame, values=roles, state="readonly", font=("Arial", 16))
role_box.pack(pady=5)

generated_username = tk.StringVar(value="")
user_label = tk.Label(
    register_frame,
    textvariable=generated_username,
    fg="white",
    bg="#0F4C75",
    font=("Arial", 14)
)
# Show a placeholder until a role is chosen
generated_username.set("Generated Username: (select a job role)")
user_label.pack(pady=5)

reg_pass = tk.Entry(register_frame, font=("Arial", 16), show="*")
reg_repass = tk.Entry(register_frame, font=("Arial", 16), show="*")

tk.Label(
    register_frame,
    text="Password Rules:\n- Minimum 6 characters\n- At least 1 uppercase letter\n- At least 1 lowercase letter\n- At least 1 number",
    fg="white",
    bg="#0F4C75",
    font=("Arial", 14)
).pack(pady=10)

tk.Label(register_frame, text="Password", fg="white", bg="#0F4C75", font=("Arial", 16)).pack()
reg_pass.pack(pady=5)
tk.Label(register_frame, text="Re-enter Password", fg="white", bg="#0F4C75", font=("Arial", 16)).pack()
reg_repass.pack(pady=5)

role_prefix = {
    "Senior Financial Advisor": "sfa",
    "Assistant Financial Advisor": "afa",
    "Data Analyst": "da",
    "Product Manager": "pm"
}

def update_username(event=None):
    role = role_box.get()
    if not role:
        generated_username.set("Generated Username: (select a job role)")
        return

    prefix = role_prefix.get(role, "usr")

    # Pick the next available username like pm123 / da123 etc.
    # (Keeps trying until it finds one not already used)
    import random
    while True:
        num = random.randint(100, 999)
        uname = f"{prefix}{num}"
        c.execute("SELECT 1 FROM users WHERE username=?", (uname,))
        if c.fetchone() is None:
            break

    generated_username.set(f"Generated Username: {uname}")

role_box.bind("<<ComboboxSelected>>", update_username)


def register_user():
    role = role_box.get().strip()
    pw = reg_pass.get().strip()
    pw2 = reg_repass.get().strip()

    # Ensure a role was chosen
    if not role:
        messagebox.showerror("Error", "Select a job role")
        return

    # Ensure username has been generated (in case user didn't change selection)
    label_text = generated_username.get()
    if ":" in label_text:
        uname = label_text.split(":", 1)[1].strip()
    else:
        uname = ""

    if not uname or uname.startswith("("):
        update_username()
        label_text = generated_username.get()
        uname = label_text.split(":", 1)[1].strip()

    if pw != pw2:
        messagebox.showerror("Error", "Passwords do not match")
        return

    if not valid_password(pw):
        messagebox.showerror("Error", "Password does not meet rules")
        return

    try:
        c.execute("INSERT INTO users (username, role, password) VALUES (?, ?, ?)", (uname, role, pw))
        conn.commit()
        messagebox.showinfo("Registered", f"Successfully registered! Your username is: {uname}")

        # Clear registration fields for next time
        role_box.set("")
        reg_pass.delete(0, tk.END)
        reg_repass.delete(0, tk.END)
        generated_username.set("Generated Username: (select a job role)")

        # Automatically return to login
        show("login")
    except sqlite3.IntegrityError:
        messagebox.showerror("Error", "Username already exists. Please choose the role again to generate a new one.")


tk.Button(register_frame, text="Register", font=("Arial", 16), command=register_user).pack(pady=10)
tk.Button(register_frame, text="Back to Login", font=("Arial", 14), command=lambda: show("login")).pack(pady=10)

# ---------------------- FORGOT PASSWORD ----------------------
forgot_frame = tk.Frame(root, bg="#0F4C75")
frames["forgot"] = forgot_frame

fp_user = tk.Entry(forgot_frame, font=("Arial", 16))


tk.Label(forgot_frame, text="Forgot Password", fg="white", bg="#0F4C75", font=("Arial", 30)).pack(pady=20)
tk.Label(forgot_frame, text="Enter Username", fg="white", bg="#0F4C75", font=("Arial", 16)).pack()
fp_user.pack(pady=10)


def go_reset():
    u = fp_user.get().strip()
    c.execute("SELECT * FROM users WHERE username=?", (u,))
    if c.fetchone():
        reset_user.set(u)
        show("reset")
    else:
        messagebox.showerror("Error", "Username not found")


tk.Button(forgot_frame, text="Next", font=("Arial", 16), command=go_reset).pack(pady=10)
tk.Button(forgot_frame, text="Back", font=("Arial", 14), command=lambda: show("login")).pack(pady=10)

# ---------------------- RESET PASSWORD ----------------------
reset_frame = tk.Frame(root, bg="#0F4C75")
frames["reset"] = reset_frame

reset_user = tk.StringVar()

rp_pass = tk.Entry(reset_frame, show="*", font=("Arial", 16))
rp_repass = tk.Entry(reset_frame, show="*", font=("Arial", 16))


tk.Label(reset_frame, text="Reset Password", fg="white", bg="#0F4C75", font=("Arial", 30)).pack(pady=20)
tk.Label(reset_frame, textvariable=reset_user, fg="white", bg="#0F4C75", font=("Arial", 20)).pack(pady=10)
tk.Label(reset_frame, text="New Password", fg="white", bg="#0F4C75", font=("Arial", 16)).pack()
rp_pass.pack(pady=10)
tk.Label(reset_frame, text="Re-enter Password", fg="white", bg="#0F4C75", font=("Arial", 16)).pack()
rp_repass.pack(pady=10)


def save_new_pw():
    pw = rp_pass.get().strip()
    pw2 = rp_repass.get().strip()
    u = reset_user.get()

    if pw != pw2:
        messagebox.showerror("Error", "Passwords do not match")
        return
    if not valid_password(pw):
        messagebox.showerror("Error", "Password does not meet rules")
        return

    c.execute("UPDATE users SET password=? WHERE username=?", (pw, u))
    conn.commit()
    messagebox.showinfo("Success", "Password updated!")
    show("login")


tk.Button(reset_frame, text="Save", font=("Arial", 16), command=save_new_pw).pack(pady=15)
tk.Button(reset_frame, text="Back to Login", font=("Arial", 14), command=lambda: show("login")).pack()

# ---------------------- MAIN MENU ----------------------
main_frame = tk.Frame(root, bg="#0F4C75")
frames["main"] = main_frame


tk.Label(main_frame, text="Main Menu", fg="white", bg="#0F4C75", font=("Arial", 32)).pack(pady=20)

def open_csv():
    filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])


tk.Button(main_frame, text="Bank Statement Analysis", font=("Arial", 18), command=open_csv).pack(pady=10)
tk.Button(main_frame, text="Database Edit / Lookup", font=("Arial", 18), command=lambda: show("db")).pack(pady=10)
tk.Button(main_frame, text="Logout", font=("Arial", 14), command=lambda: show("login")).pack(pady=20)

# ---------------------- DB MENU ----------------------
db_frame = tk.Frame(root, bg="#0F4C75")
frames["db"] = db_frame
tk.Label(db_frame, text="Database Tools", fg="white", bg="#0F4C75", font=("Arial", 28)).pack(pady=20)
tk.Button(db_frame, text="Previous Clients", font=("Arial", 16)).pack(pady=5)
tk.Button(db_frame, text="Add Client", font=("Arial", 16)).pack(pady=5)
tk.Button(db_frame, text="Previous Bank Statement", font=("Arial", 16)).pack(pady=5)
tk.Button(db_frame, text="Add Bank Statement Information", font=("Arial", 16)).pack(pady=5)
tk.Button(db_frame, text="Back", font=("Arial", 14), command=lambda: show("main")).pack(pady=20)

show("login")
root.mainloop()

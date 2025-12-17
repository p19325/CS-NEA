import tkinter as tk
from tkinter import filedialog
import os

# Create a hidden Tkinter root window
root = tk.Tk()
root.withdraw()

# Open file manager and let user pick a file
file_path = filedialog.askopenfilename(title="Select a file")

if file_path:
    file_name = os.path.basename(file_path)           
    file_extension = os.path.splitext(file_path)[1]   
else:
    file_path = None
    file_name = None
    file_extension = None
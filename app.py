
import numpy as np
import cv2
import sqlite3
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model

app = Flask(__name__)
model = load_model("brain_tumor_model.h5")

# Create DB
conn = sqlite3.connect("predictions.db")
cursor = conn.cursor()
cursor.execute('''
CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT,
    prediction TEXT
)
''')
conn.commit()
conn.close()

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["image"]
        filepath = "static/" + file.filename
        file.save(filepath)

        img = cv2.imread(filepath)
        img = cv2.resize(img, (128,128))
        img = img / 255.0
        img = np.reshape(img, (1,128,128,3))

        result = model.predict(img)
        prediction = "Tumor Detected" if result > 0.5 else "No Tumor"

        # Save to DB
        conn = sqlite3.connect("predictions.db")
        cursor = conn.cursor()
        cursor.execute("INSERT INTO results (filename, prediction) VALUES (?, ?)", (file.filename, prediction))
        conn.commit()
        conn.close()

        return render_template("result.html", prediction=prediction)

    return render_template("index.html")

@app.route("/history")
def history():
    conn = sqlite3.connect("predictions.db")
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM results")
    data = cursor.fetchall()
    conn.close()
    return render_template("history.html", data=data)

if __name__ == "__main__":
    app.run(debug=True)

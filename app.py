from flask import Flask, render_template, request, redirect, url_for, session, Response
import cv2
import numpy as np
import os
import face_recognition
import sqlite3
from datetime import date
import base64

# Initialize the Flask application
app = Flask(__name__)
app.secret_key = 'my_secret_key_123'  # Secret key for session management

# Database connection helper
def get_database_connection():
    conn = sqlite3.connect('attendance.db')
    conn.row_factory = sqlite3.Row
    return conn

# Setup database tables
def setup_database():
    with get_database_connection() as db:
        # Create students table if not exists
        db.execute('''CREATE TABLE IF NOT EXISTS students (
                   pin TEXT PRIMARY KEY,
                   fullname TEXT NOT NULL,
                   mobile TEXT NOT NULL,
                   branch TEXT NOT NULL,
                   year TEXT NOT NULL,
                   face_encoding TEXT)''')
        
        # Create attendance records table
        db.execute('''CREATE TABLE IF NOT EXISTS attendance (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   pin TEXT NOT NULL,
                   date TEXT NOT NULL,
                   status TEXT NOT NULL)''')
        
        # Create user accounts table
        db.execute('''CREATE TABLE IF NOT EXISTS users (
                   username TEXT PRIMARY KEY,
                   password TEXT NOT NULL)''')
        
        # Add default admin user if not exists
        db.execute("INSERT OR IGNORE INTO users VALUES (?, ?)", ('admin', 'adminpass'))
        db.commit()

# Run database setup
setup_database()

# Retrieve known faces from database
def load_known_faces():
    student_encodings = []
    student_ids = []
    
    with get_database_connection() as db:
        results = db.execute("SELECT pin, face_encoding FROM students").fetchall()
    
    for row in results:
        if row['face_encoding']:
            try:
                # Convert stored encoding back to numpy array
                encoding_data = base64.b64decode(row['face_encoding'])
                encoding_array = np.frombuffer(encoding_data, dtype=np.float64)
                student_encodings.append(encoding_array)
                student_ids.append(row['pin'])
            except Exception as e:
                print(f"Error loading face encoding: {e}")
                continue
    
    return student_ids, student_encodings

# Record student attendance
def record_attendance(student_id):
    today = date.today().isoformat()
    with get_database_connection() as db:
        # Check if already marked today
        existing = db.execute("SELECT * FROM attendance WHERE pin=? AND date=?", 
                            (student_id, today)).fetchone()
        if not existing:
            # Add new attendance record
            db.execute("INSERT INTO attendance (pin, date, status) VALUES (?, ?, ?)", 
                     (student_id, today, 'Present'))
            db.commit()

# Video feed generator for face recognition
def generate_camera_feed():
    camera = cv2.VideoCapture(0)
    student_ids, known_encodings = load_known_faces()
    
    while True:
        success, frame = camera.read()
        if not success:
            break

        # Process smaller frame for better performance
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_frame = small_frame[:, :, ::-1]  # Convert to RGB
        
        # Detect faces in the frame
        face_positions = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_positions)
        
        # Process each detected face
        for (top, right, bottom, left), encoding in zip(face_positions, face_encodings):
            # Scale coordinates back to original size
            top *= 4; right *= 4; bottom *= 4; left *= 4
            
            # Compare with known faces
            matches = face_recognition.compare_faces(known_encodings, encoding)
            display_name = "Unknown"
            
            if True in matches:
                match_index = matches.index(True)
                student_id = student_ids[match_index]
                record_attendance(student_id)
                
                # Retrieve student name
                with get_database_connection() as db:
                    student = db.execute("SELECT fullname FROM students WHERE pin=?", 
                                       (student_id,)).fetchone()
                    display_name = student['fullname'] if student else student_id
                
                box_color = (0, 255, 0)  # Green for recognized
            else:
                box_color = (0, 0, 255)  # Red for unrecognized
            
            # Draw rectangle and name
            cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)
            cv2.putText(frame, display_name, (left + 6, bottom - 6), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Convert frame to JPEG
        ret, jpeg = cv2.imencode('.jpg', frame)
        frame_bytes = jpeg.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    camera.release()

# Application routes
@app.route('/')
def index():
    if 'username' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        with get_database_connection() as db:
            user = db.execute("SELECT * FROM users WHERE username=? AND password=?", 
                            (username, password)).fetchone()
        
        if user:
            session['username'] = username
            return redirect(url_for('dashboard'))
        return render_template('login.html', error="Invalid username or password")
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('login'))

@app.route('/dashboard')
def dashboard():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('dashboard.html')

@app.route('/face_recognition_page')
def face_recognition_page():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('face_recognition.html')

@app.route('/video_feed')
def video_feed():
    if 'username' not in session:
        return redirect(url_for('login'))
    return Response(generate_camera_feed(), 
                  mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/add_student', methods=['GET', 'POST'])
def add_student():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        try:
            # Collect form data
            student_data = {
                'pin': request.form.get('pin', '').strip(),
                'fullname': request.form.get('fullname', '').strip(),
                'mobile': request.form.get('mobile', '').strip(),
                'branch': request.form.get('branch', '').strip(),
                'year': request.form.get('year', '').strip()
            }
            
            # Validate required fields
            if not all(student_data.values()):
                return render_template('add_student.html', error="Please complete all fields")
            
            # Process uploaded image
            image_file = request.files.get('face_image')
            if not image_file or not image_file.filename:
                return render_template('add_student.html', error="Please upload a face image")
            
            # Load and process image
            img = face_recognition.load_image_file(image_file)
            detected_faces = face_recognition.face_encodings(img)
            
            if not detected_faces:
                return render_template('add_student.html', error="No face detected in the image")
            
            # Convert face encoding to storable format
            encoding_bytes = detected_faces[0].tobytes()
            encoding_str = base64.b64encode(encoding_bytes).decode('utf-8')
            
            # Save to database
            with get_database_connection() as db:
                try:
                    db.execute(
                        "INSERT INTO students VALUES (?, ?, ?, ?, ?, ?)",
                        (student_data['pin'], student_data['fullname'], 
                         student_data['mobile'], student_data['branch'], 
                         student_data['year'], encoding_str)
                    )
                    db.commit()
                    return redirect(url_for('dashboard'))
                except sqlite3.IntegrityError:
                    return render_template('add_student.html', 
                                         error="Student ID already exists in system")
        
        except Exception as e:
            return render_template('add_student.html', error=f"System error: {str(e)}")
    
    return render_template('add_student.html')

@app.route('/student_details', methods=['GET', 'POST'])
def student_details():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        pin = request.form.get('pin', '').strip()
        if not pin:
            return render_template('student_details.html', error="Please enter a student ID")
        
        with get_database_connection() as db:
            student = db.execute("SELECT * FROM students WHERE pin=?", (pin,)).fetchone()
            
            if student:
                # Count present days
                present_days = db.execute(
                    "SELECT COUNT(*) FROM attendance WHERE pin=? AND status='Present'",
                    (pin,)
                ).fetchone()[0]
                
                # Get last attendance date
                last_record = db.execute(
                    "SELECT date FROM attendance WHERE pin=? ORDER BY date DESC LIMIT 1",
                    (pin,)
                ).fetchone()
                
                student_info = {
                    'pin': student['pin'],
                    'fullname': student['fullname'],
                    'mobile': student['mobile'],
                    'branch': student['branch'],
                    'year': student['year'],
                    'present_days': present_days,
                    'last_attendance': last_record['date'] if last_record else "No records"
                }
                return render_template('student_details.html', student=student_info)
            
        return render_template('student_details.html', error="Student not found")
    
    return render_template('student_details.html')

# Main entry point
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
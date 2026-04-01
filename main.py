import os
import sys
import cv2
import face_recognition
import faiss
import numpy as np
import pickle

class FaceRecDB:
    def __init__(self, data_path='data', model_path='model/face_db.index'):
        self.data_path = data_path
        self.model_path = model_path
        self.class_names = [] 
        self.dimension = 128  
        self.index = faiss.IndexFlatL2(self.dimension)
        
        if not os.path.exists('model'):
            os.makedirs('model')

        if os.path.exists(self.model_path):
            self.load_db()
        else:
            self.build_db()

    def build_db(self):
        known_encodings = []
        if not os.path.exists(self.data_path):
            os.makedirs(self.data_path) 
            print(f"Vừa tạo thư mục {self.data_path}. Hãy bỏ ảnh vào đó!")
            return

        for file in os.listdir(self.data_path):
            img = cv2.imread(f'{self.data_path}/{file}')
            if img is None: continue 
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            encodings = face_recognition.face_encodings(img_rgb)
            if len(encodings) > 0:
                known_encodings.append(encodings[0])
                self.class_names.append(os.path.splitext(file)[0])
        
        if known_encodings:
            vectors = np.array(known_encodings).astype('float32')
            self.index.add(vectors)
            self.save_db()
            print(f"Thành công! Số lượng ảnh: {len(self.class_names)}")

    def save_db(self):
        faiss.write_index(self.index, self.model_path)
        with open(self.model_path + '.names', 'wb') as f:
            pickle.dump(self.class_names, f)

    def load_db(self):
        self.index = faiss.read_index(self.model_path)
        with open(self.model_path + '.names', 'rb') as f:
            self.class_names = pickle.load(f) 

# --- MAIN ---
db = FaceRecDB()
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Lỗi: Không tìm thấy Camera!")
    sys.exit()

while True:
    success, img = cap.read()
    if not success: break
    
    img_small = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    img_rgb = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)

    face_locs = face_recognition.face_locations(img_rgb)
    face_encodes = face_recognition.face_encodings(img_rgb, face_locs)

    for encode, loc in zip(face_encodes, face_locs):
        query_v = np.array([encode]).astype('float32')
        D, I = db.index.search(query_v, k=1)

        name = "UNKNOWN"
        if D[0][0] < 0.4:
            name = db.class_names[I[0][0]].upper()

        y1, x2, y2, x1 = [v*4 for v in loc]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, f"{name} ({round(float(D[0][0]), 2)})", 
                    (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow('Face Recognition System', img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
import os
import cv2
import numpy as np
import time
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATASET_PATH = r"C:\Users\tarun\Downloads\task3ml\PetImages"

IMG_HEIGHT = 64           
IMG_WIDTH = 64            
SAMPLE_SIZE = 2000        # Using 2000 images for speed
TEST_SPLIT = 0.20         
RANDOM_STATE = 42

def load_data(path, sample_size):
    print(f"[INFO] Scanning directory: {path}")
    features = []
    labels = []
    
    # Check if the path exists
    if not os.path.exists(path):
        print(f"[ERROR] The folder '{path}' does not exist.")
        print("Please check if the path is correct.")
        return None, None

    cat_folder = os.path.join(path, "Cat")
    dog_folder = os.path.join(path, "Dog")
    
    image_paths = []
    
    if os.path.exists(cat_folder) and os.path.exists(dog_folder):
        print("[INFO] Found 'Cat' and 'Dog' subfolders. Loading from there...")
        
        cats = [os.path.join(cat_folder, f) for f in os.listdir(cat_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
     
        dogs = [os.path.join(dog_folder, f) for f in os.listdir(dog_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        # Combine and label
       
        image_paths = [(p, 0) for p in cats[:sample_size//2]] + [(p, 1) for p in dogs[:sample_size//2]]
        
    else:
      
        print("[INFO] Subfolders not found. Scanning main folder for filenames...")
        all_files = os.listdir(path)
        cats = [os.path.join(path, f) for f in all_files if 'cat' in f.lower()]
        dogs = [os.path.join(path, f) for f in all_files if 'dog' in f.lower()]
        
        image_paths = [(p, 0) for p in cats[:sample_size//2]] + [(p, 1) for p in dogs[:sample_size//2]]

    if len(image_paths) == 0:
        print("[ERROR] No images found! Check if your folder is empty.")
        return None, None

    print(f"[INFO] Processing {len(image_paths)} images...")
    
    start_time = time.time()
    
    for i, (img_path, label) in enumerate(image_paths):
        # 1. Read Image
        try:
            image = cv2.imread(img_path)
        except Exception as e:
            continue

        if image is None:
            continue
            
        # 2. Resize
        try:
            image = cv2.resize(image, (IMG_WIDTH, IMG_HEIGHT))
        except:
            continue
            
        # 3. HOG Features
        hog_desc = hog(image, orientations=9, pixels_per_cell=(8, 8),
                       cells_per_block=(2, 2), channel_axis=-1)
        
        features.append(hog_desc)
        labels.append(label)
        
        if (i + 1) % 500 == 0:
            print(f"       Processed {i + 1} images...")

    print(f"[INFO] Data processing complete. Time: {time.time() - start_time:.2f}s")
    return np.array(features), np.array(labels)

def main():
    X, y = load_data(DATASET_PATH, SAMPLE_SIZE)
    
    if X is None or len(X) == 0:
        return

    print(f"[INFO] Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SPLIT, random_state=RANDOM_STATE)

    print("[INFO] Building Model Pipeline...")
    model = make_pipeline(
        StandardScaler(),
        PCA(n_components=100, whiten=True, random_state=RANDOM_STATE),
        SVC(kernel='rbf', class_weight='balanced')
    )

    param_grid = {'svc__C': [1, 10], 'svc__gamma': [0.001, 0.01]}
    
    print("[INFO] Training SVM (this might take a minute)...")
    grid = GridSearchCV(model, param_grid, cv=3)
    grid.fit(X_train, y_train)
    
    print(f"[INFO] Best Params: {grid.best_params_}")

    print("\n" + "="*30)
    print("RESULTS")
    print("="*30)
    
    y_pred = grid.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=['Cat', 'Dog']))

if __name__ == "__main__":
    main()
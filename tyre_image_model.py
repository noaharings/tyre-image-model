from __future__ import annotations
from dataclasses import dataclass
import os
import cv2
import fastf1
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models


TYRE_LABELS = ["NEW", "WORN", "DONE"]
LABEL_MAP = {
    "NEW": 0,
    "WORN": 1,
    "DONE": 2,}
REVERSE_LABEL_MAP = {
    0: "NEW",
    1: "WORN",
    2: "DONE",}


#container for trained tyre image model
@dataclass
class TyreImageModelResult:
    model: tf.keras.Model
    history: tf.keras.callbacks.History
    image_df: pd.DataFrame
    test_loss: float
    test_accuracy: float
    classification_report_text: str
    confusion_matrix_df: pd.DataFrame
#load all cropped images
def load_images_from_folder(folder: str) -> tuple[list[np.ndarray], list[str]]:
    images = []
    filenames = []
    for filename in sorted(os.listdir(folder)):
        path = os.path.join(folder, filename)
        img = cv2.imread(path)
        if img is not None:
            images.append(img)
            filenames.append(filename)
    return images, filenames

#load front and back tyre images
def load_tyre_images(front_folder: str,back_folder: str,) -> tuple[list[np.ndarray], list[str], list[str]]:
    front, filefront = load_images_from_folder(front_folder)
    back, fileback = load_images_from_folder(back_folder)
    ims = front + back
    allfiles = filefront + fileback
    sides = ["front"] * len(front) + ["back"] * len(back)
    return ims, allfiles, sides


#make tyre texture more visible
def manipulate(img: np.ndarray) -> np.ndarray:
    #convert BGR to LAB
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    #L=lightness/brightness, A=green/red, B=blue/yellow
    l_channel, a_channel, b_channel = cv2.split(lab)
    #improve local contrast
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(10, 10))
    cl = clahe.apply(l_channel)

    #sharpen rubber surface detail
    blur = cv2.GaussianBlur(cl, (3, 3), 0)
    sharp = cv2.addWeighted(cl, 1.8, blur, -0.8, 0)
    #highlight fine texture/degradation
    laplacian = cv2.Laplacian(sharp, cv2.CV_64F)
    laplacian = cv2.convertScaleAbs(laplacian)
    final = cv2.addWeighted(sharp, 0.8, laplacian, 0.4, 0)

    return final
#resize image without stretching
def resize_with_padding(img: np.ndarray,target_size: tuple[int, int] = (224, 224),pad_value: int = 0,) -> np.ndarray:
    target_w, target_h = target_size

    #make sure images are grayscale / 2D
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    h, w = img.shape[:2]
    #scale image so it fits inside target size
    scale =min(target_w / w, target_h / h)
    new_w =int(w * scale)
    new_h =int(h * scale)
    resized = cv2.resize(img, (new_w, new_h))
    #create empty padded image
    padded =np.full((target_h, target_w), pad_value, dtype=resized.dtype)

    #center resized image
    x_offset=(target_w - new_w) // 2
    y_offset = (target_h - new_h)//2

    padded[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    return padded

#prepare images for CNN
def prepare_images(images: list[np.ndarray]) -> list[np.ndarray]:
    manipulated_fixed = []

    for img in images:
        temp=manipulate(img)
        temp =resize_with_padding(temp)
        manipulated_fixed.append(temp)
    return manipulated_fixed
#load FastF1 session
def load_session(year: int,gp: str,session_type: str,cache_folder: str = "cache",):
    fastf1.Cache.enable_cache(cache_folder)
    session = fastf1.get_session(year, gp, session_type)
    session.load()
    return session


#convert image filename like 00-00-10.jpg to timedelta
def image_time_from_filename(filename: str) -> pd.Timedelta:
    base = os.path.splitext(filename)[0]
    h, m, s = base.split("-")
    return pd.Timedelta(hours=int(h), minutes=int(m), seconds=int(s))

#match images to FastF1 laps and add tyre labels
def create_image_dataframe(filenames: list[str],images: list[np.ndarray],session,driver: str,) -> pd.DataFrame:
    laps = session.laps
    driver_laps = laps[laps["Driver"] == driver].copy()
    #time since first lap start
    driver_laps["TimeTick"] = driver_laps["LapStartTime"] - driver_laps["LapStartTime"].iloc[0]
    #create lap intervals
    driver_laps["LapEndTime"] = driver_laps["TimeTick"].shift(-1)
    #give final lap an end time
    driver_laps.loc[driver_laps.index[-1], "LapEndTime"] = (
        driver_laps["TimeTick"].iloc[-1] + pd.Timedelta(minutes=3))
    #create image dataframe
    image_df = pd.DataFrame({
        "filename": filenames,
        "image": images,})
    image_df["ImageTime"] = image_df["filename"].apply(image_time_from_filename)
    #match each image to the most recent lap start
    image_df = pd.merge_asof(
        image_df.sort_values("ImageTime"),
        driver_laps.sort_values("TimeTick"),
        left_on="ImageTime",
        right_on="TimeTick",
        direction="backward",)
    #keep only images inside the lap interval
    image_df = image_df[image_df["ImageTime"] < image_df["LapEndTime"]].reset_index(drop=True)

    #add labels
    conditions = [
        (image_df["TyreLife"] >= 1) & (image_df["TyreLife"] <= 3),
        (image_df["TyreLife"] >= 6) & (image_df["TyreLife"] <= 12),
        (image_df["TyreLife"] >= 18),]
    image_df["TyreLabel"] = np.select(conditions, TYRE_LABELS, default="DROP")
    image_df = image_df[image_df["TyreLabel"] != "DROP"].reset_index(drop=True)
    return image_df


#prepare data for CNN
def make_cnn_data(image_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    model_df = image_df[image_df["TyreLabel"].isin(TYRE_LABELS)].copy()
    x =np.stack(model_df["image"].values)
    x= x.astype("float32") / 255.0
    x= np.expand_dims(x, axis=-1)

    y= model_df["TyreLabel"].map(LABEL_MAP).values
    return x, y, model_df
#calculate class weights
def make_class_weights(y_train: np.ndarray) -> dict[int, float]:
    class_weights_array = compute_class_weight(class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train,)

    class_weights = {int(cls): float(weight)
        for cls, weight in zip(np.unique(y_train), class_weights_array)}

    return class_weights
#create CNN model
def build_tyre_image_model() -> tf.keras.Model:
    model = models.Sequential([
        layers.Input(shape=(224, 224, 1)),

        #layer 1
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        #layer 2
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        #layer 3
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(3, activation="softmax"),])
#compile model
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],)
    return model


#train tyre image model
def train_tyre_image_model(
    image_df: pd.DataFrame,
    epochs: int = 40,
    batch_size: int = 16,
) -> TyreImageModelResult:
    x, y, model_df = make_cnn_data(image_df)

    #start with a random split
    x_train, x_test, y_train, y_test, df_train, df_test = train_test_split( x,y,model_df,test_size=0.2,random_state=42,stratify=y,)
    class_weights = make_class_weights(y_train)
    model = build_tyre_image_model()

    #train the model
    history = model.fit(x_train,y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        class_weight=class_weights,)

    test_loss, test_accuracy = model.evaluate(x_test, y_test)
    y_pred_probs = model.predict(x_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    report = classification_report(y_test,
        y_pred,
        target_names=TYRE_LABELS,)

    cm = confusion_matrix(y_test, y_pred)

    cm_df = pd.DataFrame(
        cm,
        index=["Actual_NEW", "Actual_WORN", "Actual_DONE"],
        columns=["Pred_NEW", "Pred_WORN", "Pred_DONE"],)

    return TyreImageModelResult(
        model=model,
        history=history,
        image_df=image_df,
        test_loss=float(test_loss),
        test_accuracy=float(test_accuracy),
        classification_report_text=report,
        confusion_matrix_df=cm_df,)
#predict one tyre image
def predict_tyre_image(model: tf.keras.Model,img: np.ndarray,) -> str:
    img =manipulate(img)
    img =resize_with_padding(img)
    img =img.astype("float32") / 255.0
    img =np.expand_dims(img, axis=(0, -1))
    prediction= model.predict(img)
    label_id =int(np.argmax(prediction, axis=1)[0])
    return REVERSE_LABEL_MAP[label_id]
import matplotlib.pyplot as plt

from tyre_image_model import (
    load_tyre_images,
    prepare_images,
    load_session,
    create_image_dataframe,
    train_tyre_image_model,
)


FRONT_FOLDER = "Tires_front"
BACK_FOLDER = "Tires_back"
CACHE_FOLDER = "cache"

YEAR = 2023
GP = "QATAR"
SESSION_TYPE = "R"
DRIVER = "VER"


def main() -> None:
    #load images
    ims, allfiles, sides = load_tyre_images(
        front_folder=FRONT_FOLDER,
        back_folder=BACK_FOLDER,
    )
    print("Number of images:", len(ims))
    print("Number of filenames:", len(allfiles))
    print("Number of side labels:", len(sides))
    #prepare images
    manipulated_fixed = prepare_images(ims)
    print("Number of prepared images:", len(manipulated_fixed))
    print("Image shapes:", set(img.shape for img in manipulated_fixed))

    #load FastF1 data
    session = load_session(year=YEAR,
        gp=GP,
        session_type=SESSION_TYPE,
        cache_folder=CACHE_FOLDER,)

    #create dataframe with labels
    image_df = create_image_dataframe(filenames=allfiles,images=manipulated_fixed,
        session=session,
        driver=DRIVER,)

    print(image_df[[
        "filename",
        "ImageTime",
        "TimeTick",
        "LapEndTime",
        "Compound",
        "Stint",
        "TyreLife",
        "TyreLabel",]].head(30))

    print(image_df["TyreLabel"].value_counts())

    #show example images
    sample = image_df.sample(9, random_state=42)
    plt.figure(figsize=(10, 10))

    for i, (_, row) in enumerate(sample.iterrows()):
        plt.subplot(3, 3, i + 1)
        plt.imshow(row["image"], cmap="gray")
        plt.title(f'{row["TyreLabel"]} | Lap {row["LapNumber"]}')
        plt.axis("off")

    plt.tight_layout()
    plt.show()

    #train model
    result = train_tyre_image_model(
        image_df=image_df,
        epochs=40,
        batch_size=16,
    )

    print("Test accuracy:", result.test_accuracy)
    print("Test loss:", result.test_loss)

    #plot accuracy
    plt.figure(figsize=(8, 5))
    plt.plot(result.history.history["accuracy"], label="train accuracy")
    plt.plot(result.history.history["val_accuracy"], label="validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.show()
    #plot loss
    plt.figure(figsize=(8, 5))
    plt.plot(result.history.history["loss"], label="train loss")
    plt.plot(result.history.history["val_loss"], label="validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()

    print(result.classification_report_text)
    print(result.confusion_matrix_df)
    #save model
    result.model.save("models/tyre_image_model.keras")

if __name__ == "__main__":
    main()
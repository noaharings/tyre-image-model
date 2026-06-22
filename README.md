## Tyre Image Classification Model

This project classifies F1 tyre images into three states: NEW, WORN, and DONE. The images were taken from onboard camera footage, where the camera view switched between front and rear tyres. Because of this, the images were separated into two folders: front tyre images and rear tyre images.

The images were first cropped and then preprocessed before training. I manipulated the images with OpenCV to make the tyre texture more visible. After this, all images were resized to the same size. I used padding instead of stretching, so the original tyre shape would stay intact.

The labels were created using the timestamp in each image filename. There was one image every 10 seconds, and the timestamp was used to match each image to the correct lap data. From this, the compound and stint lap number were added to every image. The tyre state was then labelled as NEW, WORN, or DONE, with intervals between the labels to avoid unclear cases where consecutive laps looked almost the same.

The data was split randomly into training and test data. At first, the model reached around 55% accuracy. This was better than a random guess of 33%, but the model did not properly learn all three tyre states. One problem was that there were more WORN images than NEW and DONE images, so the model started to predict WORN too often. To solve this, I added class weights, so mistakes on smaller classes counted more during training.

Another problem was that the first labels were too close together. For example, lap 4 and lap 5 could have different labels, even though the tyre still looked almost the same. I improved this by using wider intervals between the tyre states.

The final model is a simple CNN, because the dataset has only around 500 images. The CNN has three convolution layers with 32, 64, and 128 filters. After this, the output is flattened into one vector and passed through dense layers. I also used dropout, which randomly disables neurons during training to reduce overfitting.

The training process was evaluated with accuracy, loss curves, and a confusion matrix.The model is still being improved, but this showed that the tyre images contain useful visual information about tyre degradation.

## How to Run
First, install the required Python packages:
```bash
pip install -r requirements.txt
```
Run the model with:

```bash
python run_tyre_image_model.py
```

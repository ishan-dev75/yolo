Overall task Requirements:
We want to to run Object detection on a image using a YOLO.pt model.
Then we need to convert YOLO.pt model to onnx model and again we have to run Object detection on the onnx model.
And at last we have to compare both results and find the difference between them.

Steps to achieve the task:
1. Run Object detection on the YOLO.pt model.
2. Convert YOLO.pt model to onnx model.
3. Run Object detection on the onnx model.
4. Compare both results and find the difference between them.


STEP-1 : 
First all please install the necessary dependencies for the task.
Create a virtual environment and install the necessary dependencies with version number.

STEP-2 :
I have create three folder for the task.
1. model
2. images
3. results

In the Modal folder I have kept the YOLO.pt model.
In the Images folder I have kept the image on which we have to run the object detection.
In the Results folder I have kept the results of the object detection.


Now, Please write the code to run the object detection on the YOLO.pt model using ultralytics library and run inference on the image and save the results in the results folder.


STEP-3 :
Greet Job! Out first milestone is completed.
Now we have to convert the YOLO.pt model to onnx model.
Do not overwrite the existing code, just add the code to convert the YOLO.pt model to onnx model.
Then using ONNX model run the object detection on the same image from images folder and save the results in the results folder.

STEP-4 :
Now evaluate IoU comparison between the results of the YOLO.pt model and the ONNX model and find the difference between them.
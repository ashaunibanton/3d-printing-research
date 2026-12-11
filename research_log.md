# Research Log: 3D Printing Defects Detection

### 11/16/26
Today, I finished the first reading, "Real-time defect detection for FDM 3D printing using lightweight model deployment." From what I read, the paper mostly talks about using a computer vision model to detect defects in 3D prints in real time. It uses YOLOv8 to identify five types of defects. I found the approach they used interesting because detecting defects while printing is a useful way to help prevent wasted time and materials.

### 11/19/26
I've finished the second and third assigned readings. The second was called, "LLM-3D Print: Large Language Models to monitor and control 3D printing." This one discussed the idea of comparing direct image analysis with an agent that uses a classifier as a tool. And the third paper was called, "LLM-ADAM: A Generalizable LLM Agent Framework for Pre-Print Anomaly Detection in Additive Manufacturing." The third paper mostly focuses on using an AI agent to analyze G-code before even starting the printing process. Both of these readings helped me understand some of the different ways AI can be incorporated into 3D printing.

## Week 2:
No major progress this week due to Thanksgiving break.

## Week 3:
### 11/30/26

### Dataset: FDM-3D-Printing-Defect-Dataset
### Repository: [Additive Manufacturing Benchmark](https://huggingface.co/datasets/ppak10/Additive-Manufacturing-Benchmark?utm_source=chatgpt.com)

I selected this dataset for training the image classifier. One issue I noticed with this dataset is that it does not include defect-free prints, so I will eventually need to find another source of images for that category.

Here is the distribution of defects in the dataset:

![Graphed data showing the number of images per defect type](images/Images%20per%20Defect.png)


### 12/01/26
As established yesterday, the dataset has 1,912 images across the five categories of cracking, layer shifting, off platform, stringing, and warping. I noticed that the dataset is imbalanced, especially for off platform, which has much fewer examples. Today, I created a custom PyTorch Dataset class to handle the images and labels. The class decodes the images, converts them to RGB, applies the image transformation, and converts its defect label into a numerical value.

### 12/02/26
I began implementing the image classifier using a pretrained ResNet-18 model with weights from ImageNet. I then replaced the model's original final layer with a new layer with five outputs, corresponding to the five defect categories in the dataset. I also created separate DataLoaders for the training, validation, and testing subsets (using a batch size of 32). The training DataLoader shuffles the images between epochs, while the validation and testing DataLoaders don't. Now the classifier is set up to receive an image and produce predictions across the five defects.

### 12/04/26
Today I trained the ResNet-18 classifier for 15 epochs. I evaluated the model on the validation set after each epoch and saved the best-performing model based on validation accuracy. The results were incredibly (and suspiciously) high. Training and validation accuracy reached almost 100% and the model achieved 100% accuracy on the test set across all five defects. I also evaluated the classifier using precision, recall, and F1-score to look at its performance for each defect category. Something must have went wrong in my logic/use of the dataset which is leading to these unexpectedly high results.

![Results across training epochs](images/epochs.png)

![Classification report](images/classification%20report.png)

### 12/09/26

I noticed that my images were not saving inside of the research log, so I went ahead and fixed that. In addition, I kept running out of GPU memory while training the model, so I resized the images to 224 × 224. I was concerned that resizing the images into squares might distort the data and affect how the model processes them, but I decided to fix it another time if it turns out to be an issue. Afterwards, I continued evaluating the ResNet-18 classifier. I investigated the 99% accuracy obtained through the splitting and concluded that this result was too high to accurately reflect the model's ability to generalize to unseen prints. I suspect that the data leakage is occurring because the dataset consists of camera frames captured about every 30 seconds during individual prints, meaning images from the same print is likely appearing in both the training and testing sets.

### 12/10/26

Today, I continued my progress on fixing the accuracy problem by testing the classifier using physical print-level splitting instead of randomly splitting individual images. I found that accuracy dropped to around 60%, which proved that my previous results were likely unrealistic. I then removed 161 duplicate image variants ending in _original and _aug, extracted timestamps from image filenames, and grouped images into individual prints using a 10-minute gap between consecutive frames as the rule for identifying a new print. I also expanded model evaluation across multiple splits and am tracking overall accuracy, per-class performance, and confusion matrices. The goal for the classifier is to reach a minimum of 70% accuracy, and so I will continue working towards that goal.


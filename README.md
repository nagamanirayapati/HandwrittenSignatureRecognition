#  Handwritten Signatures Recognition using Digital Image Processing and Neural Networks

This project implements a Handwritten Signature Forgery Detection system using deep learning models such as **VGG16**, **ResNet50**, and **MobileNetV2**.  
It classifies input signature images as **Real** or **Forged**, based on pretrained models and digital image processing techniques.

---

## 🧠 Project Overview
The system uses a combination of **Digital Image Processing (DIP)** and **Convolutional Neural Networks (CNNs)** to extract signature patterns and detect forgery.  
The workflow:

1. **Preprocessing**
   - Grayscale conversion  
   - Edge detection  
   - Thresholding  
   - Noise removal  

2. **Feature Extraction**
   - CNN-based feature extraction  
   - Comparison using pretrained models  

3. **Classification**
   - Outputs whether the signature is **Real** or **Forged**



---

## 🚀 How to Run the Project

###  Clone the repository
```bash
git clone https://github.com/nagamanirayapati/HandwrittenSignatureRecognition.git
cd HandwrittenSignatureRecognition
2️⃣ Install required libraries
pip install -r requirements.txt
3️⃣ Run the signature detection script
python "signature-forgery detection.py"
4️⃣ Upload a test signature image
The system will process the image and display whether it is Real or Forged.









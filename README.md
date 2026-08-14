# Facial Emotion Recognition with Deep Learning

## Proje Hakkında

Bu proje, yüz ifadelerinden insan duygularını otomatik olarak tanımayı amaçlayan bir **Facial Emotion Recognition (FER)** sistemidir.

Çalışmada derin öğrenme tabanlı **Convolutional Neural Network (CNN)** mimarileri kullanılarak yüz ifadelerinin farklı duygu sınıflarına ayrılması hedeflenmiştir.

Projenin temel amacı, yüz görüntülerinden duygu özelliklerini otomatik olarak öğrenebilen bir model geliştirmek ve bu modelin farklı veri setleri üzerindeki başarımını değerlendirmektir.

Çalışma kapsamında özellikle:

- Veri setlerinin hazırlanması ve ön işlenmesi
- Yüz görüntülerinin duygu sınıflarına ayrılması
- CNN tabanlı modellerin eğitilmesi
- Transfer Learning yaklaşımının incelenmesi
- Model performanslarının değerlendirilmesi
- Farklı mimarilerin karşılaştırılması

üzerinde çalışılmıştır.

---

## Kullanılan Veri Setleri

Projede yüz ifadelerinden duygu tanıma alanında yaygın olarak kullanılan veri setlerinden yararlanılmıştır.

### FER2013

FER2013, gerçek dünya koşullarından elde edilen yüz görüntülerinden oluşan ve Facial Emotion Recognition alanında yaygın olarak kullanılan bir veri setidir.

Veri setinde 7 temel duygu sınıfı bulunmaktadır:

- Angry
- Disgust
- Fear
- Happy
- Sad
- Surprise
- Neutral

FER2013 görüntüleri 48×48 piksel boyutunda gri tonlamalı yüz görüntülerinden oluşmaktadır.

### RAF-DB

RAF-DB (Real-world Affective Faces Database), gerçek dünya koşullarında çekilmiş yüz görüntülerinden oluşmaktadır.

Veri seti farklı yüz pozları, aydınlatma koşulları ve gerçek yaşam ortamlarındaki değişkenlikleri içermesi nedeniyle modelin gerçek dünya koşullarındaki başarımını değerlendirmek açısından önemlidir.

---

## Proje Yapısı

Proje aşağıdaki klasör yapısında düzenlenmiştir:

```text
Facial-Emotion-Recognition/
│
├── 01_Datasets/
│   ├── FER2013/
│   └── RAF-DB/
│
├── 02_Models/
│   ├── CNN/
│   ├── ResNet50/
│   ├── MobileNetV2/
│   └── EfficientNet/
│
├── 03_Notebooks/
│   ├── data_preprocessing/
│   ├── model_training/
│   └── evaluation/
│
├── 04_Results/
│   ├── accuracy/
│   ├── loss/
│   ├── confusion_matrix/
│   └── classification_reports/
│
├── 05_Literature/
│   ├── papers/
│   ├── literature_review/
│   └── references/
│
├── 06_Paper/
│   ├── latex/
│   ├── figures/
│   └── tables/
│
├── 07_Presentation/
│
└── 08_Code/
    ├── preprocessing/
    ├── training/
    ├── evaluation/
    └── inference/

# -*- coding: utf-8 -*-
"""
Created on Sun Feb 18 19:12:59 2024

@author: Ahmed
"""

# importing necessary libs

import numpy as np
import pickle

model1 = pickle.load(open('model1', 'rb'))
model2 = pickle.load(open('model2', 'rb'))
model3 = pickle.load(open('model3', 'rb'))
model4 = pickle.load(open('model4', 'rb'))
# Take input from the user
feature1 = float(input("Enter value for H2: "))
feature2 = float(input("Enter value for CH4: "))
feature3 = float(input("Enter value for C2H6: "))
feature4 = float(input("Enter value for C2H4: "))
feature5 = float(input("Enter value for C2H2: "))
# Create a list of input features
input_features = [feature1, feature2, feature3, feature4, feature5]
# perform inference with four methods
prediction1 = model1.predict([input_features])
prediction2 = model2.predict([input_features])
prediction3 = model3.predict([input_features])
prediction4 = model4.predict([input_features])

prediction1 = np.argmax(prediction1)
prediction2 = np.argmax(prediction2)
prediction3 = np.argmax(prediction3)
prediction4 = np.argmax(prediction4)
print(f"method No.1 prediction is -> {prediction1}")
print(f"method No.2 prediction is -> {prediction2}")
print(f"method No.3 prediction is -> {prediction3}")
print(f"method No.4 prediction is -> {prediction4}")
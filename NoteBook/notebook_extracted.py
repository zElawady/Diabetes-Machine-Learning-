import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import missingno as msn
import joblib
import plotly.express as px

# sklearn 
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_predict, cross_val_score, GridSearchCV, RandomizedSearchCV

# algorithms
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
import xgboost as xgb

# metrics 
from sklearn.metrics import confusion_matrix, roc_curve, auc, roc_auc_score, precision_recall_curve, average_precision_score,classification_report, make_scorer, balanced_accuracy_score


# deep learning
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
# check the data
Data_path = r"D:\2-Machine Learning\Dataset For Machine Learning\diabetes_dataset__2019.csv"

if os.path.exists(Data_path):
    df = pd.read_csv(Data_path)
    print(df.head())
else:
    print("Data dose\'n exist")
# show the head
df.head()
# some info about the data
df.info()
# check nulls using pandas 
df.isna().sum()
# check nulls using missingno
msn.matrix(df)
df.head(7)
df["Diabetic"] = df["Diabetic"].replace(' no', 'no')

# Create the count plot with Plotly
fig = px.histogram(df, x="Age", color="Diabetic", barmode="overlay", title="Age Distribution")

# Show the plot
fig.show()

# Diabetic destribution
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x="Diabetic")
plt.title("Diabetic Destribution")
plt.show()
Gender_count = df["Gender"].value_counts()
Gender_count
# Gender perentage
labels = ["Male", "Female"]
values = [Gender_count.values[0], Gender_count.values[1]]

# Create the pie chart with Plotly
fig = px.pie(names=labels, values=values, title="Gender Percentage", 
             labels={"names": "Gender", "values": "Percentage"},
             hole=0.3)

# Show the plot
fig.show()
#  Histogram of Ages
plt.figure(figsize=(10, 6))
sns.histplot(df['Age'], bins=20, kde=True)
plt.title('Distribution of Ages')
plt.xlabel('Age')
plt.ylabel('Count')
plt.show()

#  Box Plot of BMI
fig = px.box(df, x='BMI', title='Distribution of BMI', labels={'BMI': 'BMI'})

# Show the plot
fig.show()
#  Count Plot for High Blood Pressure
plt.figure(figsize=(10, 6))
sns.countplot(x='highBP', data=df)
plt.title('High Blood Pressure Distribution')
plt.xlabel('High Blood Pressure')
plt.ylabel('Count')
plt.show()
#  Pair Plot for Selected Numerical Features
selected_features = ['BMI', 'Sleep', 'Pregancies']
sns.pairplot(df[selected_features])
plt.suptitle('Pair Plot for Selected Numerical Features', y=1.02)
plt.show()
#  Bar Chart for Stress Levels
plt.figure(figsize=(10, 6))
sns.countplot(x='Stress', data=df)
plt.title('Stress Levels Distribution')
plt.xlabel('Stress Level')
plt.ylabel('Count')
plt.show()
# histograme to the numeric colunms
df.hist(figsize=(10, 6))
plt.show()
# replace some values
df["Pdiabetes"] = df["Pdiabetes"].replace('0', 'no')
df["BPLevel"] = df["BPLevel"].replace('normal ', 'normal')
df["BPLevel"] = df["BPLevel"].replace('High', 'high')
df["BPLevel"] = df["BPLevel"].replace('Low', 'low')
df["RegularMedicine"] = df["RegularMedicine"].replace('o', 'no')
# Drop the nulls
df = df.dropna()
# check the nulls 
df.isna().sum()
# function to get the dtype for the columns
def get_dtype():
    
    # get the categorical features
    categorical_features = [col for col in df.columns if df[col].dtype==object]
    # get the numerical features
    numerical_features = [col for col in df.columns if df[col].dtype!=object]
    
    if categorical_features and numerical_features:
        return categorical_features, numerical_features
    
    elif categorical_features:
        return categorical_features
    
    elif numerical_features:
        return numerical_features

categorical_features, numerical_features = get_dtype()
# get the categorical features
categorical_features
# get the numerical features
numerical_features
df.sample(7)
# show the unique values in the categorical features
for i in categorical_features:
    print(f"the unique values for ({i}) is {df[i].unique()}")
    print("--"*50)
# encode the categorical features
for col in categorical_features:
    df.loc[:, col] = LabelEncoder().fit_transform(df.loc[:, col])
# show the unique values for the categorical features after encoded it
for i in categorical_features:
    print(f"the unique values for ({i}) is {df[i].unique()}")
    print("--"*50)
# heatmap to show the correlation between the features and the target
plt.figure(figsize=(15, 12))
sns.heatmap(data=df.corr(), annot=True, fmt="0.2f", linecolor="k", 
            linewidths=0.2, cmap="coolwarm")
# split to features and target data
X = df.drop(columns=["Diabetic"])  # features
y = df["Diabetic"]  # target
# make normalization to the data
data_normalized = MinMaxScaler().fit_transform(X)
data_normalized
y = y.astype(int)
X_train, X_test, y_train, y_test = train_test_split(data_normalized, y, random_state=42, test_size=0.3, shuffle=True)
print(f"The X_train shape == {X_train.shape}")
print(f"The y_train shape == {y_train.shape}")
print(f"The X_test shape == {X_test.shape}")
print(f"The y_test shape == {y_test.shape}")
# Random Forest
RandomForest = RandomForestClassifier()

params = {
    "n_estimators": np.arange(100, 300, 50),
    "max_depth": np.arange(5, 15, 3),
    "min_samples_split": np.arange(2, 10, 2),
    "min_samples_leaf": np.arange(1, 5, 1),
    "criterion": ["gini", "entropy", "log_loss"]
}

score = make_scorer(balanced_accuracy_score)

RandomSearch = GridSearchCV(estimator=RandomForest, param_grid=params, cv=5,
                           n_jobs=-1, verbose=1, scoring=score)

RandomSearch.fit(X_train, y_train)
# show the best parameters
RandomSearch.best_params_
# make the model 
RandomForestModel = RandomSearch.best_estimator_
# make cross validation
cross_validation = cross_val_score(estimator=RandomForestModel, X=X_train, y=y_train, scoring="balanced_accuracy",
                                  cv=5, n_jobs=-1)
print(f"The Scores is ==> {cross_validation}")
print("--"*50)
print(f"The Mean Of The Scores is ==> {cross_validation.mean()}")

print("**"*50)

# make cross validation to predict
cross_validation_pred = cross_val_predict(estimator=RandomForestModel, X=X_train, y=y_train, method="predict",
                                         cv=5, n_jobs=-1)
# Compute the confusion matrix
confusion = confusion_matrix(y_train, cross_validation_pred)

# Create a heatmap with Seaborn
plt.figure(figsize=(8, 6))
sns.heatmap(confusion, annot=True, fmt='d', cmap='Blues', cbar=False,
            annot_kws={'size': 14, 'weight': 'bold'}, linewidths=.5)

# Customize labels and title
plt.xlabel('Predicted', fontsize=14, fontweight='bold')
plt.ylabel('Actual', fontsize=14, fontweight='bold')
plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
plt.show()
# show the feature importance 
importance = RandomForestModel.feature_importances_
importance
# columns
columns = X.columns
# plot the Feature Importance
plt.figure(figsize=(12, 7))
plt.barh(y=columns, width=importance)
plt.title("Feature Importance")
plt.show()
# make prediction
y_pred_RandomForest = RandomForestModel.predict(X_test)
y_pred_RandomForest

# prediction
pd.DataFrame(np.c_[y_pred_RandomForest, y_test], columns=["prediction", "Actual"])
# Compute the confusion matrix on the test
confusion = confusion_matrix(y_test, y_pred_RandomForest)

# Create a heatmap with Seaborn
plt.figure(figsize=(8, 6))
sns.heatmap(confusion, annot=True, fmt='d', cmap='Blues', cbar=False,
            annot_kws={'size': 14, 'weight': 'bold'}, linewidths=.5)

# Customize labels and title
plt.xlabel('Predicted', fontsize=14, fontweight='bold')
plt.ylabel('Actual', fontsize=14, fontweight='bold')
plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
plt.show()
print("\033[1mThe Classification Report on Test Data\033[0m\n")
classification_rep = classification_report(y_test, y_pred_RandomForest)
print(classification_rep)
# Calculate ROC curve and AUC
fpr, tpr, thresholds = roc_curve(y_test, y_pred_RandomForest)
roc_auc = auc(fpr, tpr)

# Calculate precision-recall curve and AUC
precision, recall, _ = precision_recall_curve(y_test, y_pred_RandomForest)
average_precision = average_precision_score(y_test, y_pred_RandomForest)

# Plot ROC curve
plt.figure(figsize=(10, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (AUC = {:.2f})'.format(roc_auc))
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()
# the scores
print(f"The Score On The Train => {RandomForestModel.score(X_train, y_train)*100:0.2f} %")
print(f"The Score On The Test => {RandomForestModel.score(X_test, y_test)*100:0.2f} %")
# XGboost Model
XgboostModel = xgb.XGBClassifier()

params = {
    "n_estimators" : np.arange(50, 200, 10),
    "max_depth" : np.arange(2, 10, 1),
    "learning_rate" : np.arange(0.1, 1, 0.1),
    "subsample" : np.arange(0.2, 1, 0.25),
    "alpha" :  np.arange(0.1, 1, 0.1)
}

score = make_scorer(balanced_accuracy_score)

RandomSearch = RandomizedSearchCV(estimator=XgboostModel, param_distributions=params, 
                                  cv=5,n_jobs=-1, verbose=1,n_iter=3500, scoring=score)

RandomSearch.fit(X_train, y_train)
# show the best parameters
RandomSearch.best_params_
# make the model 
XGboostModel = RandomSearch.best_estimator_
# make cross validation
cross_validation = cross_val_score(estimator=XGboostModel, X=X_train, y=y_train, scoring="balanced_accuracy",
                                  cv=5, n_jobs=-1)
print(f"The Scores is ==> {cross_validation}")
print("--"*50)
print(f"The Mean Of The Scores is ==> {cross_validation.mean()}")

print("**"*50)

# make cross validation to predict
cross_validation_pred = cross_val_predict(estimator=XGboostModel, X=X_train, y=y_train, method="predict",
                                         cv=5, n_jobs=-1)

# Compute the confusion matrix
confusion = confusion_matrix(y_train, cross_validation_pred)

# Create a heatmap with Seaborn
plt.figure(figsize=(8, 6))
sns.heatmap(confusion, annot=True, fmt='d', cmap='Blues', cbar=False,
            annot_kws={'size': 14, 'weight': 'bold'}, linewidths=.5)

# Customize labels and title
plt.xlabel('Predicted', fontsize=14, fontweight='bold')
plt.ylabel('Actual', fontsize=14, fontweight='bold')
plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
plt.show()
# show the feature importance 
importance = XGboostModel.feature_importances_
importance
# columns
columns = X.columns
# plot the Feature Importance
plt.figure(figsize=(12, 7))
plt.barh(y=columns, width=importance)
plt.title("Feature Importance")
plt.show()
# make prediction
y_pred_XGboost = XGboostModel.predict(X_test)
y_pred_XGboost
# prediction
pd.DataFrame(np.c_[y_pred_XGboost, y_test], columns=["prediction", "Actual"])
# Compute the confusion matrix on the test
confusion = confusion_matrix(y_test, y_pred_XGboost)

# Create a heatmap with Seaborn
plt.figure(figsize=(8, 6))
sns.heatmap(confusion, annot=True, fmt='d', cmap='Blues', cbar=False,
            annot_kws={'size': 14, 'weight': 'bold'}, linewidths=.5)

# Customize labels and title
plt.xlabel('Predicted', fontsize=14, fontweight='bold')
plt.ylabel('Actual', fontsize=14, fontweight='bold')
plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
plt.show()
print("\033[1mThe Classification Report on Test Data\033[0m\n")
classification_rep = classification_report(y_test, y_pred_XGboost)
print(classification_rep)
# Calculate ROC curve and AUC
fpr, tpr, thresholds = roc_curve(y_test, y_pred_XGboost)
roc_auc = auc(fpr, tpr)

# Calculate precision-recall curve and AUC
precision, recall, _ = precision_recall_curve(y_test, y_pred_XGboost)
average_precision = average_precision_score(y_test, y_pred_XGboost)

# Plot ROC curve
plt.figure(figsize=(10, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (AUC = {:.2f})'.format(roc_auc))
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()
# the scores
print(f"The Score On The Train => {XGboostModel.score(X_train, y_train)*100:0.2f} %")
print(f"The Score On The Test => {XGboostModel.score(X_test, y_test)*100:0.2f} %")
# features numbers
X_train.shape[1]
# number of classes
len(np.unique(y_train))
# bult the model
my_model = Sequential([
    Dense(128, activation="relu", input_shape=(X_train.shape[1], )),
    Dropout(0.2),
    Dense(64, activation="relu"),
    Dense(32, activation="relu"),
    Dropout(0.3),
    Dense(16, activation="relu"),
    Dense(8, activation="relu"),
    Dense(len(np.unique(y_train)), activation="sigmoid")
])
my_model.summary()
# compile the model
my_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"], run_eagerly=True)
from tensorflow.keras.utils import to_categorical

num_classes = 2

y_train_encoded = to_categorical(y_train, num_classes=num_classes)
y_test_encoded = to_categorical(y_test, num_classes=num_classes)

# EarlyStopping to prevent overfitting
early_stopping_model = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1)

# ModelCheckpoint
checkpoint = ModelCheckpoint(filepath='best_model.h5',
                             monitor='val_loss',
                             mode='min',
                             save_best_only=True,
                             save_weights_only=False,
                             verbose=1)

# Add both callbacks to the list
callbacks_list = [early_stopping_model, checkpoint]


# Use callbacks_list in your model.fit
history = my_model.fit(x=X_train, y=y_train_encoded, epochs=100,validation_data=(X_test, y_test_encoded), callbacks=callbacks_list)
# The style
sns.set(style='whitegrid')

# Plotting training history
plt.figure(figsize=(12, 5))

# Plot accuracy
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy', linestyle='-', marker='o', markersize=5)
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linestyle='-', marker='o', markersize=5)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()

# Plot loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss', linestyle='-', marker='o', markersize=5)
plt.plot(history.history['val_loss'], label='Validation Loss', linestyle='-', marker='o', markersize=5)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training and Validation Loss')
plt.legend()

plt.tight_layout()
plt.show()
# Evaluate the model on the test set
loss, accuracy = my_model.evaluate(X_test, y_test_encoded)
print(f"Test Accuracy: {accuracy*100:.2f}%")
print(f"Test Loss: {loss:.4f}")
# The Prediction
prediction = my_model.predict(X_test)
prediction[:10]
predictions = []
for i in range(len(prediction)):
    predictions.append(np.argmax(prediction[i]))
print(predictions[:20])
# Compute the confusion matrix
confusion = confusion_matrix(y_test, predictions)
# Create a heatmap with Seaborn
plt.figure(figsize=(8, 6))
sns.heatmap(confusion, annot=True, fmt='d', cmap='Blues', cbar=False,
            annot_kws={'size': 14, 'weight': 'bold'}, linewidths=.5)

# Customize labels and title
plt.xlabel('Predicted', fontsize=14, fontweight='bold')
plt.ylabel('Actual', fontsize=14, fontweight='bold')
plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
plt.show()
print("\033[1mThe Classification Report on Test Data\033[0m\n")
classification_rep = classification_report(y_test, predictions)
print(classification_rep)
# Calculate ROC curve and AUC
fpr, tpr, thresholds = roc_curve(y_test, predictions)
roc_auc = auc(fpr, tpr)

# Calculate precision-recall curve and AUC
precision, recall, _ = precision_recall_curve(y_test, predictions)
average_precision = average_precision_score(y_test, predictions)

# Plot ROC curve
plt.figure(figsize=(10, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (AUC = {:.2f})'.format(roc_auc))
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()
from google.colab import drive
drive.mount('/content/drive')

# Save the best deep learning model on the MyDrive
my_model.save("/content/drive/MyDrive/my_model.h5")
# Load the deep learning model that saved on the MyDrive
from tensorflow.keras.models import load_model
my_model = load_model("/content/drive/MyDrive/my_model.h5")

# Evaluate the model on the test set
loss, accuracy = my_model.evaluate(X_test, y_test_encoded)
print(f"Test Accuracy: {accuracy*100:.2f}%")
print(f"Test Loss: {loss:.4f}")


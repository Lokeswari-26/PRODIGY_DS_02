import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------
# Create Sample Titanic Dataset
# --------------------------------
data = {
    'Survived': [1, 0, 1, 1, 0, 0, 1, 0, 1, 1],
    'Pclass': [1, 3, 2, 1, 3, 2, 1, 3, 2, 1],
    'Sex': ['female', 'male', 'female', 'female', 'male',
            'male', 'female', 'male', 'female', 'female'],
    'Age': [29, 35, np.nan, 22, 40, 28, 19, np.nan, 31, 25],
    'Fare': [100, 15, 30, 80, 10, 25, 120, 8, 45, 90]
}

df = pd.DataFrame(data)

# --------------------------------
# Display Dataset Information
# --------------------------------
print("Dataset:")
print(df)

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# --------------------------------
# Data Cleaning
# --------------------------------

# Fill missing ages with median
df['Age'].fillna(df['Age'].median(), inplace=True)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# --------------------------------
# Statistical Summary
# --------------------------------
print("\nStatistical Summary:")
print(df.describe())

# --------------------------------
# EDA Visualizations
# --------------------------------

# 1. Survival Distribution
plt.figure(figsize=(5,4))
df['Survived'].value_counts().plot(kind='bar', color=['red', 'green'])
plt.title('Survival Distribution')
plt.xlabel('Survived')
plt.ylabel('Count')
plt.show()

# 2. Gender Distribution
plt.figure(figsize=(5,4))
df['Sex'].value_counts().plot(kind='bar', color=['skyblue', 'pink'])
plt.title('Gender Distribution')
plt.xlabel('Gender')
plt.ylabel('Count')
plt.show()

# 3. Age Distribution
plt.figure(figsize=(6,4))
plt.hist(df['Age'], bins=5, color='lightgreen', edgecolor='black')
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.show()

# 4. Passenger Class Distribution
plt.figure(figsize=(5,4))
df['Pclass'].value_counts().sort_index().plot(kind='bar', color='orange')
plt.title('Passenger Class Distribution')
plt.xlabel('Class')
plt.ylabel('Count')
plt.show()

# 5. Fare Distribution
plt.figure(figsize=(6,4))
plt.hist(df['Fare'], bins=5, color='purple', edgecolor='black')
plt.title('Fare Distribution')
plt.xlabel('Fare')
plt.ylabel('Frequency')
plt.show()

# 6. Correlation Matrix
corr = df[['Survived', 'Pclass', 'Age', 'Fare']].corr()

plt.figure(figsize=(6,5))
plt.imshow(corr, cmap='coolwarm')
plt.colorbar()
plt.xticks(range(len(corr.columns)), corr.columns, rotation=45)
plt.yticks(range(len(corr.columns)), corr.columns)
plt.title('Correlation Matrix')
plt.tight_layout()
plt.show()

# --------------------------------
# Observations
# --------------------------------
print("\nObservations:")
print("1. Missing Age values were filled using the median age.")
print("2. More females survived than males in this sample dataset.")
print("3. First-class passengers tended to pay higher fares.")
print("4. Age and fare show variation across passengers.")
print("5. The charts help identify patterns and trends in the data.")
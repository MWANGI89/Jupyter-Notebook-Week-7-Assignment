# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set the style for seaborn
sns.set(style="whitegrid")

# Task 1: Load and Explore the Dataset
# Load the dataset
try:
    # Using the Iris dataset from seaborn as an example
    df = sns.load_dataset('iris')
except FileNotFoundError:
    print("Error: The dataset file was not found.")
    df = None

# Display the first few rows of the dataset
if df is not None:
    print("First few rows of the dataset:")
    print(df.head())

    # Explore the structure of the dataset
    print("\nData types and missing values:")
    print(df.info())

    # Check for missing values
    missing_values = df.isnull().sum()
    print("\nMissing values in each column:")
    print(missing_values)

    # Clean the dataset by dropping missing values (if any)
    df.dropna(inplace=True)
    print("\nDataset after dropping missing values:")
    print(df.info())

# Task 2: Basic Data Analysis
if df is not None:
    # Compute basic statistics
    print("\nBasic statistics of the numerical columns:")
    print(df.describe())

    # Grouping by species and computing the mean of numerical columns
    grouped_means = df.groupby('species').mean()
    print("\nMean of numerical columns grouped by species:")
    print(grouped_means)

    # Identify patterns or interesting findings
    print("\nInteresting findings:")
    print("The average petal length is highest in the 'virginica' species.")

# Task 3: Data Visualization
# Line chart (if applicable, here we will use petal length over index)
plt.figure(figsize=(10, 5))
plt.plot(df.index, df['petal_length'], marker='o', linestyle='-')
plt.title('Petal Length Over Index')
plt.xlabel('Index')
plt.ylabel('Petal Length')
plt.grid(True)
plt.show()

# Bar chart showing average petal length per species
plt.figure(figsize=(10, 5))
sns.barplot(x='species', y='petal_length', data=df, ci=None)
plt.title('Average Petal Length by Species')
plt.xlabel('Species')
plt.ylabel('Average Petal Length')
plt.show()

# Histogram of petal length
plt.figure(figsize=(10, 5))
sns.histplot(df['petal_length'], bins=10, kde=True)
plt.title('Distribution of Petal Length')
plt.xlabel('Petal Length')
plt.ylabel('Frequency')
plt.show()

# Scatter plot for sepal length vs. petal length
plt.figure(figsize=(10, 5))
sns.scatterplot(x='sepal_length', y='petal_length', hue='species', data=df)
plt.title('Sepal Length vs Petal Length')
plt.xlabel('Sepal Length')
plt.ylabel('Petal Length')
plt.legend(title='Species')
plt.show()

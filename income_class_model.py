#classifing personal income model 

# to work with datframe 
import pandas as pd

# to perform numerical operation
import numpy  as np 

# to visualize data
# import matplotlib.pyplot as plt
import seaborn as sns

#to partition tha data 
from sklearn.model_selection import train_test_split

#importing the library for logistic regression
from sklearn.linear_model import LogisticRegression

#importing performences metrices - accuracy score and confusion matrix
from sklearn.metrics import accuracy_score,confusion_matrix

#importing data 
data_income =pd.read_csv("income.csv")

#creating a deep copy of original data 
data = data_income.copy()

# to check a veriable data type
print(data.info())

#check for missing values 
data.isnull().sum()

#summary of numerical variable
summary_num = data.describe()
print(summary_num)

summary_cate = data.describe(include ="object")
print(summary_cate)

#frequency of each categories
data["JobType"].value_counts()
data["occupation"].value_counts()

#checking for uniqe classess
print(np.unique(data["JobType"]))
print(np.unique(data["occupation"]))
#there exists " ?" insteadof nan

data = pd.read_csv("income.csv" , na_values = [" ?"])

#data pre processing
data.isnull().sum()

#axis = 1 -->to consider at least one column values is missing
missing = data[data.isnull().any(axis = 1)]

# missing values in jobtype & occupation 
data2 = data.dropna(axis = 0)


#Relationship between independent variables
numeric_data = data.select_dtypes(exclude="object")

correlation = numeric_data.corr()


"""cross tables and data visualization"""
#exctrating the column names
data2.columns

#gender proportion table:
gender = pd.crosstab(index = data2["gender"],
                     columns= "count",
                     normalize =True)
print(gender)

# gender vs. Status
gender_salstat = pd.crosstab(index = data2["gender"],
                             columns = data2["SalStat"],
                             margins= True ,
                             normalize= True)
print(gender_salstat)


#frequency distibution of "salary status"
salstat = sns.countplot(data2["SalStat"])

#histogram of age
sns.displot(data2["age"] , bins = 10 , kde = False)

#Box plot - age vs. Salary status 
sns.boxplot(data2["SalStat"] , data2["age"])
data2.groupby("SalStat")["age"].median()


###############################################
""" Logistic regression model"""
###############################################

# Reindexing the salary status names to 0,1
np.unique(data2["SalStat"])
data2["SalStat"] = data2["SalStat"].map({' greater than 50,000':1, ' less than or equal to 50,000':0})
print(data2["SalStat"])


new_data =pd.get_dummies(data2, drop_first = True)

#storing the column names
columns_list =list(new_data.columns)
print(columns_list)

#separating the column names
features = list(set(columns_list) - set(["SalStat"]))
print(features)

#storing the output values in y
y = new_data["SalStat"].values
print(y)

#storing the values from the input fratures
x = new_data[features].values
print(x)

#spliting the data into train and test
train_x, test_x , train_y , test_y = train_test_split(x,y, test_size = 0.3, random_state=0)

# make an instances of the model
logistic = LogisticRegression()

# fitting the values for x and y
logistic.fit(train_x, train_y)
logistic.coef_
logistic.intercept_


#pridiction from test data
prediction = logistic.predict(test_x)
print(prediction)

#confusion matrix
confusion_metrix = confusion_matrix(test_y, prediction)
print(confusion_metrix)

#calculating the accuracy
accuracy_score1 = accuracy_score(test_y , prediction)
print(accuracy_score1)

#printing the missing sample values from prediction 
print("missing sampple : %d" % (test_y != prediction).sum())


#################################################################################
"""Logistic regrssion - removing insignificant variables"""
#################################################################################
data3 = data2.copy()
# data2["SalStat"] = data["SalStat"] 

# #Reindexing the salary status names to 0 1
# data2["SalStat"] = data2["SalStat"].map({' greater than 50,000':1, ' less than or equal to 50,000':0})
# print(data2["SalStat"])

cols1 = ["gender" , "nativecountry", "race", "JobType"]
new_data1 = data3.drop(cols1, axis = 1)

new_data1 = pd.get_dummies(new_data1, drop_first = True)

#storing the column names
columns_list = list(new_data.columns)
print(columns_list)

#separating the column names
features1 = list(set(columns_list) - set(["SalStat"]))
print(features1)

#storing the output values in y
y1 = new_data1["SalStat"].values
print(y1)

#storing the values from the input fratures
x1 = new_data1[features1].values
print(x1)

#spliting the data into train and test
train_x1, test_x1 , train_y1 , test_y1 = train_test_split(x1,y1, test_size = 0.3, random_state=0)

# make an instances of the model
logistic1 = LogisticRegression()

# fitting the values for x and y
logistic1.fit(train_x1, train_y1)
logistic1.coef_
logistic1.intercept_


#pridiction from test data
prediction1 = logistic1.predict(test_x1)
print(prediction1)

#confusion matrix
confusion_metrix1 = confusion_matrix(test_y1, prediction1)
print(confusion_metrix1)

#calculating the accuracy
accuracy_score2 = accuracy_score(test_y1 , prediction1)
print(accuracy_score2)

#printing the missing sample values from prediction 
print("missing sampple : %d" % (test_y1 != prediction1).sum())




##################################################################################
"""KNN"""
##################################################################################

#importing the libray of knn
from sklearn.neighbors import KNeighborsClassifier

#import library for plotting 
import matplotlib.pyplot as plt

#storing the k nearest neighbours classifier
KNN_classifier = KNeighborsClassifier(n_neighbors=18)

#fitting the values for x and y
KNN_classifier.fit(train_x, train_y)

#predicting the test values with model
prediction2 = KNN_classifier.predict(test_x)
print(prediction2)

#perforamance metric check
confusion_metrix2 = confusion_matrix(test_y, prediction2)
print("\t","predicted values")
print("original values" , "\n" ,confusion_metrix2)


#calculating the accuracy
accuracy_score3 = accuracy_score(test_y,prediction2)
print(accuracy_score3)

print("misclassfied samples: %d" % (test_y !=prediction2).sum())




"""
effect of K values 

"""

misclassified_smaple = []

#calculating error for k values between 1 and 20
for i in range(1,20):
    knn = KNeighborsClassifier(n_neighbors=i)
    knn.fit(train_x, train_y)
    pred_i = knn.predict(test_x)
    misclassified_smaple.append((test_y != pred_i).sum())
    
print(misclassified_smaple)
    
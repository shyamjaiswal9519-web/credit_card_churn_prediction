#!/usr/bin/env python
# coding: utf-8

# # Exploratory Data Analysis

# In[126]:


import pandas as pd 
df = pd.read_csv(r"C:\Users\shyam\OneDrive\Documents\Credit Card Churn Project\BankChurners.csv")


# In[127]:


# we are given the dataset of customers on their banking nehaviour and we will be using that to build a classification model that will help us predict an unseeen data of a customer; whether that customer will churn or not churn
df.head(5)


# In[128]:


df


# In[129]:


df.head(5)


# In[130]:


df.tail(5)


# In[131]:


import matplotlib.pyplot as plt
import seaborn as sns 
import numpy as np 


# In[132]:


df['Attrition_Flag'].value_counts()
# so this gives us the count of the two distinct customers


# In[133]:


columns = ['Dependent_count',
         'Customer_Age',
       'Months_on_book', 'Total_Relationship_Count', 'Months_Inactive_12_mon',
       'Contacts_Count_12_mon', 'Credit_Limit', 'Total_Revolving_Bal',
       'Avg_Open_To_Buy', 'Total_Amt_Chng_Q4_Q1', 'Total_Trans_Amt',
       'Total_Trans_Ct', 'Total_Ct_Chng_Q4_Q1', 'Avg_Utilization_Ratio']


# In[134]:


df.isnull().sum()
# so the dataset is not containing any missing values 


# In[135]:


df.info()


# In[136]:


df.shape


# In[137]:


df.describe()


# # Data Preprocessing - Encoding
# 
# Converting categorical variables be it target label or features into the numbers 

# In[138]:


# our taget label or variable is categorical so we need to convert them into the numbers so as to make ml algorithm read the data 
# also there are several categorical features as well which needs to converted into numbers or binaries or dummies  

# since the customer id and the last two variables are not useful in our ml algorithm; lets drop that 
# so dropping these three columns using the drop function
df = df.drop(columns = ['CLIENTNUM','Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_1','Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_2'])


# In[139]:


df


# In[140]:


# since attrition flag is our target label so we need to convert make it numerical from categorical 
# to do the same we use label encoding from preprocessing module of scikit learn

from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()
df['Attrition_Flag'] = df['Attrition_Flag'].map({
    'Attrited Customer': 1,
    'Existing Customer': 0
})
# so we have assigned numbers to the categories within the target label; 1 corresponds to Attrited Customer(Churned/Didn't stay) and 0 corresponds to Existing customer
# so we are fitting the target label column and then tranforming it into the numbers 


# In[141]:


df['Attrition_Flag'].value_counts()
# now we have succesfully encoded the label


# In[142]:


num_columns = ['Customer_Age', 'Dependent_count',
         'Months_on_book',
       'Total_Relationship_Count', 'Months_Inactive_12_mon',
       'Contacts_Count_12_mon', 'Credit_Limit', 'Total_Revolving_Bal',
       'Avg_Open_To_Buy', 'Total_Amt_Chng_Q4_Q1', 'Total_Trans_Amt',
       'Total_Trans_Ct', 'Total_Ct_Chng_Q4_Q1', 'Avg_Utilization_Ratio','Attrition_Flag'] 
plt.figure(figsize=(12, 9))
corr = df[num_columns].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0)
plt.title("Correlation Heatmap")
plt.show()


# In[143]:


# now let us have a look at the categories of the Education
df['Education_Level'].value_counts()

# since education is ordinal; meaning they can ordered 
# Doctrate>PG>Graduate>College>High School>Uneducated>Unknown

# let us now use one hot encoder to convert these categorical features into the numbers


# In[144]:


from sklearn.preprocessing import OrdinalEncoder

education_categories= ['Uneducated',
             'High School',
             'College',
             'Graduate',
             'Post-Graduate',
             'Doctorate',
             'Unknown']

# df['Gender'].value_counts()
# since gender has only two categories let us now encode them
# although gender is not ordinal but we can use OrdinalEncoder because it has only two categories 
# had there been more than three categories (male,fenale and transgender),we would have used OneHotEncoder to convert them into numbers 

gender_categories = ['F',
                     'M']

encoder = OrdinalEncoder(categories = [education_categories,gender_categories])
df[['Education_Level','Gender']] = encoder.fit_transform(df[['Education_Level','Gender']])

# so we have successfully encoded the Education_Level which can be seen by printing that column


# In[145]:


df[['Education_Level','Gender']]


# In[146]:


df


# In[147]:


df['Income_Category'].value_counts()


# In[148]:


df['Income_Category'].value_counts()
# This categorical varaible is also ordinal let us use ordinal encoder to convert them into numbers 

from sklearn.preprocessing import OrdinalEncoder


income_categories = ['Less than $40K',
                     '$40K - $60K',
                     '$60K - $80K',
                     '$80K - $120K',
                     '$120K +',
                     'Unknown']

encoder = OrdinalEncoder(categories = [income_categories])

df['Income_Category'] = encoder.fit_transform(df[['Income_Category']])


# In[149]:


df['Income_Category'] 

#  so we have also successfully conveted income category into numbers 


# In[150]:


df


# In[151]:


df[df['Card_Category']=='Platinum']


# In[152]:


print(df['Card_Category'].nunique())


# In[153]:


df['Card_Category'].value_counts()

# since credit card type are also ordinal so using the OrdinalEncoder tool to convert them into the numbers 

card_categories = ['Blue',
                   'Silver',
                   'Gold',
                   'Platinum']
from sklearn.preprocessing import OrdinalEncoder
encoder = OrdinalEncoder(categories = [card_categories])
df['Card_Category'] = encoder.fit_transform(df[['Card_Category']])



# In[154]:


df["Marital_Status"].nunique()


# In[155]:


# now turning to the next categorical feature which is not ordinal
# to convert them into the numbers we use OneHotEncoder 
df["Marital_Status"].value_counts()

import pandas as pd 
dummies = pd.get_dummies(df['Marital_Status'],dtype = int)
dummies


# In[156]:


df


# In[157]:


# now let us merge this dataframe with our dataframe we have been working so far
df = pd.concat([df,dummies],axis = 1 )


# In[158]:


df


# In[159]:


# now let us drop the marital status variable and also one of the dummies to avoid model falling into dummy variable trap before we start building any ml model 
df.drop(columns = ['Marital_Status'],inplace = True)


# In[160]:


df


# # Splitting into train and test

# In[161]:


df.info()
# so clearly there are no missing values in the encoded dataset


# In[162]:


#  now let us split the datset into training and test data 
from sklearn.model_selection import train_test_split


# In[163]:


x = df.drop(columns = 'Attrition_Flag')  
y = df['Attrition_Flag']            


# In[164]:


x_train, x_test, y_train, y_test = train_test_split(x,y, test_size = 0.2,random_state = 42)


# In[165]:


x_train.shape


# In[166]:


x_test.shape


# In[167]:


y_train.value_counts()


# In[168]:


df['Attrition_Flag'].value_counts()


# In[169]:


# so the data has split into the specified size and also the two datset contains the binary values of the target in that proportion only which is good to have 


# # Scaling 

# In[170]:


# since we don't have any missing values in the datset so we don't need to use imputation
# let us scale features to a same scale so that machine learning algorithm doesn't treat features with larger range inherently more important than thee smaller one

# let us create a pipeline for the same 

from sklearn.preprocessing import StandardScaler 
scaling =  StandardScaler()
x_train_trans = scaling.fit_transform(x_train)
x_test_trans =  scaling.transform(x_test) #leaving the label data as is 
# so we have successfully scaled all the featues to a similar scale also known as Standardization


# In[171]:


y_train.value_counts()


# In[172]:


y_test.value_counts()


# In[173]:


# let us convert these scaled features into df
x_train_trans = pd.DataFrame(x_train_trans, columns = x_train.columns)
x_train_trans
x_test_trans = pd.DataFrame(x_test_trans, columns = x_test.columns)
x_test_trans
# so this is how the scaled training data looks like


# # Testing different models

# In[174]:


# now that we have split the data,encoded them and scaled them,let us now use different models for this classification task 


# # Logistic Regression Classsifier

# In[175]:


from sklearn.linear_model import LogisticRegression
log_model = LogisticRegression(max_iter = 20)


# since we have four dummies in our dataset so let's remove it from the training dataset to eliminate the possibilties of dummy variable trap in logit model.
x_tr_tsf = x_train_trans.drop(columns = 'Unknown')
# converting the training dataset back into the array 
features_train = np.array(x_tr_tsf)


# In[176]:


# Fitting the data to the model or training the model using training data to get the estimated parameters that fits the actual data very well
log_model.fit(features_train,y_train)

# the maximum iteration that the ml alogirthm took to get the best paraameters is 16
# by deafualt the iteration number is 100


# In[177]:


# so the estimated regression coeffiecients are - 
log_model.coef_


# In[178]:


# intercept coefficient of logit model -
log_model.intercept_


# In[179]:


# let us now predict on training data using the model we have built
log_model.predict(features_train) # 0 means attrited customer and 1 means existing customer 
print('Predicted Values: ',log_model.predict(features_train)[:5])
print('Actual Values: ',list(y_train[:5]))
from sklearn.metrics import accuracy_score
score =  accuracy_score(y_train[:5],log_model.predict(features_train)[:5])
score

# so the model on training data shows 100% accuracy


# In[180]:


x_tr_tsf =  x_test_trans.drop(columns ='Unknown')

# converting this test dataset back into array
features_test = np.array(x_tr_tsf)


# In[181]:


# let us now test the data using the test set 

lprediction = log_model.predict(features_test)

from sklearn.metrics import accuracy_score
score =  accuracy_score(y_test,lprediction)
score


# In[182]:


# evaluation of the model - 
from sklearn.metrics import accuracy_score
score =  accuracy_score(y_test,lprediction)

from sklearn.metrics import precision_score
pscore =precision_score(y_test,lprediction)

from sklearn.metrics import recall_score
rscore =recall_score(y_test,lprediction)

from sklearn.metrics import f1_score
f1score = f1_score(y_test,lprediction)

print(f'Accuracy Score: {score * 100:.2f}%')
print(f'Precison Score: {pscore*100:.2f}%')
print(f'Recall Score: {rscore*100:.2f}%')
print(f'F1 Score: {f1score*100:.2f}%') 

# Precision Score - of all those for whom model predicted won't stay actually only 77% didn't stay; for rest the model prected to not stay but they actually stayed (False Positive)
# Recall  - of all those who didn't stay the model could detect only 56% of them; so false negative


# In[183]:


# the accuracy score is good meaning the predictiom is accurate  but the accuracy score alone is not enough to evaluate classification model
# let us use the  other metrics to evaluate the model 

# Confusion Matrix
from sklearn.metrics import confusion_matrix
matrix = confusion_matrix(y_test,lprediction)
print(matrix)

# so if we see the confusion matrix that tells us how many times the model got confused,the main diagonal elements are non zero but other are also non-zero
# this means we don't have perfect classifier


# #  Random Forest Classsiifier 

# In[184]:


 # now let us build a RandomForestClassifier

# x_train_trans
# x_test_trans

from sklearn.ensemble import RandomForestClassifier
classifier = RandomForestClassifier(random_state=42)
classifier.fit(x_train,y_train) #note that not all algorthms required scaled features; RFC if one of them


# In[185]:


classifier.predict(x_train_trans[:5])


# In[186]:


print('Predicted Values: ',classifier.predict(x_train[:5]))
print('Actual Values: ', list(y_train[:5]))


# In[187]:


# accuracy score of this model on training data 
from sklearn.metrics import accuracy_score 
score = accuracy_score(y_train[:5],classifier.predict(x_train[:5]))
print(f'Accuracy Score: {score*100:.2f}%')


# In[188]:


# let us test the model using the test data; how tw model performs on test data  
x_test_trans

rpredictions = classifier.predict(x_test)


# In[189]:


from sklearn.metrics import accuracy_score,precision_score,recall_score,confusion_matrix,f1_score

score = accuracy_score(y_test,rpredictions)
pscore = precision_score(y_test,rpredictions)
rscore = recall_score(y_test,rpredictions)
f1score = f1_score(y_test,rpredictions)

print(f'Accuracy Score: {score*100:.2f}%')
print(f'Precision Score: {pscore*100:.2f}%')
print(f'Recall Score: {rscore*100:.2f}%')
print(f'F1 Score: {f1score*100:.2f}%')


# In[190]:


matrix = confusion_matrix(y_test,rpredictions)
matrix


# # KNN Classifier 

# In[191]:


from sklearn.neighbors import KNeighborsClassifier
k_classifier = KNeighborsClassifier()
k_classifier.fit(x_train_trans,y_train)


# In[192]:


# let us now test the training data on the model we have built 
k_classifier.predict(x_train_trans[:5])


# In[193]:


print('Predicted Values: ', k_classifier.predict(x_train_trans[:5]))
print('Actual Values: ', list(y_train[:5]))

# so the model is doing great on training data which is obvious as well 


# In[194]:


# let us test this model on test data to actually evaluate how ell the model if performing on the data the machine didn;t see before  
kpredictions = k_classifier.predict(x_test_trans)


# In[195]:


from sklearn.metrics import accuracy_score,precision_score,recall_score,confusion_matrix,f1_score

score = accuracy_score(y_test,kpredictions)
pscore = precision_score(y_test,kpredictions)
rscore = recall_score(y_test,kpredictions)
f1score = f1_score(y_test,kpredictions)

print(f'Accuracy Score: {score*100:.2f}%')
print(f'Precision Score: {pscore*100:.2f}%')
print(f'Recall Score: {rscore*100:.2f}%')
print(f'F1 Score: {f1score*100:.2f}%')


# # Decision Tree Classifier 

# In[197]:


from sklearn.tree import DecisionTreeClassifier
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(x_train,y_train)


# In[198]:


dt_model.predict(x_train[:5])


# In[199]:


# testing the model on training data 

print('Predicted Values: ',dt_model.predict(x_train[:5]))
print('Actual Values: ',list(y_train[:5]))

# as usual performing well on training 


# In[200]:


# let us test on the test data 
dpredictions = dt_model.predict(x_test)


# In[201]:


from sklearn.metrics import accuracy_score,precision_score,recall_score,confusion_matrix,f1_score

score = accuracy_score(y_test,dpredictions)
pscore = precision_score(y_test,dpredictions)
rscore = recall_score(y_test,dpredictions)
f1score = f1_score(y_test,dpredictions)

print(f'Accuracy Score: {score*100:.2f}%')
print(f'Precision Score: {pscore*100:.2f}%')
print(f'Recall Score: {rscore*100:.2f}%')
print(f'F1 Score: {f1score*100:.2f}%')


# # XGBoost Classifier

# In[202]:


from xgboost import XGBClassifier
xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=5,            
    learning_rate=0.05,     
    subsample=0.9,         
    colsample_bytree=0.9,  
    eval_metric='logloss',  
    random_state=42
    )
xgb_model.fit(x_train,y_train ) #unlike logistic, linear and knn classifier the xgboost Classifier doesn't require scaled features  


# In[203]:


# testing the model on training data 

print('Predicted Values: ',xgb_model.predict(x_train[:5]))
print('Actual Values: ',list(y_train[:5]))

# as usual performing well on training


# In[204]:


# let us test on the test data 
xpredictions = xgb_model.predict(x_test)


# In[205]:


from sklearn.metrics import accuracy_score,precision_score,recall_score,confusion_matrix,f1_score

score = accuracy_score(y_test,xpredictions)
pscore = precision_score(y_test,xpredictions)
rscore = recall_score(y_test,xpredictions)
f1score = f1_score(y_test,xpredictions)

print(f'Accuracy Score: {score*100:.2f}%')  
print(f'Precision Score: {pscore*100:.2f}%')
print(f'Recall Score: {rscore*100:.2f}%')
print(f'F1 Score: {f1score*100:.2f}%')

# Recall score = 88.69 - meaning for all those who actually churned or didn't continue business with the bank, the model could detect only 88.99% 
# Precision Score = 90.91 - For all those predicted to churn by the model only around 91% actually churned 
# F1 Score - It's the harmonic mean of the Precision and Recall.


# In[206]:


# Classification report - gives us precision,recall and f1 score for every class of label
from sklearn.metrics import classification_report
print("XGBoost")
print(classification_report(y_test, xpredictions, target_names=['Existing', 'Attrited']))

# note that classification report for a given model gives us the values of several score for all the class or categories of the target label.
# here we have two classes existing and churn

# precision score for existing tells us that for all the predicted to exist by the model only 98% actually continued; the rest 2% who were predicted to exist actually did not continue business with the bank 


# In[207]:


results = {}

def add_result(name, y_true, y_pred):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    results[name] = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'F1': f1_score(y_true, y_pred)
    }


add_result('Logistic Regression', y_test,lprediction)
add_result('Random Forest', y_test, rpredictions)    
add_result('KNN', y_test, kpredictions)
add_result('Decision Tree', y_test, dpredictions)
add_result('XGBoost', y_test, xpredictions)

results_df = pd.DataFrame(results).T.sort_values('F1', ascending=False)
results_df


# In[208]:


# so scores like F1, recall and accuracy for xgboost is domainating the other models tested in this project. Also, precision score is the second highest
# we will choose xgboost as our final model for credit card churn prediction 
# xg boost model is able to detect almost 80% of the churners and also for all the model predicts to churn; 90 of them actually churn which is good prediction
# which model we will choose also depends on the retention team whether missing a churner costs more than getting false negative( model predicts not churn but actually churned)


# Second-highest precision (0.909), just barely behind Random Forest's 0.928 
# - but that tiny precision edge for Random Forest comes at a real cost: its recall drops to 0.786, meaning it misses noticeably more churners (about 21% missed vs. XGBoost's 11% missed)

# XGboost dominates on almost all metrics and thus it becomes our best model for Credic Card Churn prediction.


# # Best model - XGBoost 

# In[209]:


# let us now give this model an unseen data corresponding to a customer to predict if the customer would churn next quarter or won't
# converting the df into array
np.array(x_train)


# In[210]:


np.array(x_train)[4]


# In[211]:


x_train.columns


# In[212]:


x_train.shape


# # Prediction on new data using the best model we built

# In[213]:


customer = ([[5.000e+01, 0.000e+00, 1.000e+00, 4.000e+00, 2.000e+00, 0.000e+00,
       3.900e+01, 5.000e+00, 3.000e+00, 4.000e+00, 2.720e+03, 1.926e+03,
       7.940e+02, 6.020e-01, 3.806e+03, 6.100e+01, 7.940e-01, 7.080e-01,
       0.000e+00, 0.000e+00, 1.000e+00, 0.000e+00]])
xgb_model.predict(customer)

#  so the customer whose corresponding banking behaviour is reflected through the data above containig age,gender,variables on transaction amount,number,etc is predicted to continue doing businesss with the bank.


# In[214]:


# Since our XGBoost model is the best model of all those tested for this classification task 
# Let us now see why did this model predicts what it predicts and which features drove the churn probability and which features matter the most for churn prediction overall and in which direction.


# In[215]:


# SHAP Feature importance plot - 
# this plot tells us which feature in the dataset is more important; meaning which feature drives the churn probability more 

import shap
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(x_test)
shap.summary_plot(shap_values, x_test, plot_type="bar")


# if we see the plot the feature total no of transanction made in last 12 months has the longest bar 
# it means this feature drives the predicted churn prob more than any other feature in the model

# in other word a lot of variationv in the predicted prob of churn is explained by total transaction count feature 


# In[216]:


# SHAP Beeswarm plot - 
# it tells us the feature importance and in addition tells us direction in which the churn prob goues up and down using color distinction
shap.summary_plot(shap_values, x_test)

# the beeswarm plot tells us how important each features are for our model; color tells us feature value - red(high) and blue(low) and the 
# horizontal axis tells us the impact on churn or churn probability  
# towards right the churn prob increases which to the left it decreases

# Explanation for Total transaction amount 
# This feature is important; second more important. If total transaction amount is high this pushes the churn prob up which seems obvious as well from real world 
# if transaction amount is low it reduces the churn prob


# In[217]:


import joblib

joblib.dump(xgb_model, 'churn_model_xgb.pkl')
joblib.dump(list(x_train.columns), 'model_columns.pkl')

# This saves our XGB model 


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





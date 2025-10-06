import numpy as np
import pandas as pd
import ast
import nltk
import pickle
from nltk.stem.porter import PorterStemmer
from sklearn.metrics.pairwise import cosine_similarity

credits =pd.read_csv('tmdb_5000_credits.csv')
movies =pd.read_csv('tmdb_5000_movies.csv')
movies=movies.merge(credits, on="title")
movies=movies[['movie_id','title','overview','genres','keywords','cast','crew']]

movies.dropna(inplace=True)#drop the rows with null values

def convert(obj):
    l=[]
    for i in ast.literal_eval(obj):
        l.append(i['name'])
    return l

def convert3(obj):
    l=[]
    count=0
    for i in ast.literal_eval(obj):
        if count!=3:
            l.append(i['name'])
            count+=1
        else:
            break
            
    return l

def convert4(obj):
    l=[]
    for i in ast.literal_eval(obj):
        if i['job']=='Director':
            l.append(i['name'])
            break
    return l

movies['genres']=movies['genres'].apply(convert)
movies['keywords']=movies['keywords'].apply(convert)
movies['cast'] = movies['cast'].apply(convert3)
movies['crew']=movies['crew'].apply(convert4)
movies['overview']=movies['overview'].apply(lambda x:x.split())

movies['genres']=movies['genres'].apply(lambda x:[i.replace(" ","") for i in x])#remove the space between words
movies['keywords']=movies['keywords'].apply(lambda x:[i.replace(" ","") for i in x])#remove the space between words
movies['cast']=movies['cast'].apply(lambda x:[i.replace(" ","") for i in x])#remove the space between words
movies['crew']=movies['crew'].apply(lambda x:[i.replace(" ","") for i in x])#remove the space between words

movies['tags']=movies['overview']+movies['genres']+movies['keywords']+movies['cast']+movies['crew']  #merge the lists to form a tag list
new_df=movies[['movie_id','title','tags']]
new_df['tags']=new_df['tags'].apply(lambda x:" ".join(x))#join the list 
new_df['tags']=new_df['tags'].apply(lambda x:x.lower())


ps=PorterStemmer()
def stem(text):
    y=[]

    for i in text.split():
        y.append(ps.stem(i))
    return " ".join(y)

new_df['tags']=new_df['tags'].apply(stem)
from sklearn.feature_extraction.text import CountVectorizer
cv=CountVectorizer(max_features=5000,stop_words='english')
vectors=cv.fit_transform(new_df['tags']).toarray()#creating vectors for above data
similarity=cosine_similarity(vectors)
def recommend(movie):
    movie_index=new_df[new_df['title']==movie].index[0]
    distances=similarity[movie_index]
    movies_list=sorted(list(enumerate(distances)),reverse=True,key=lambda x:x[1])[1:6]

    for i in  movies_list:
        print(new_df.iloc[i[0]].title)

pickle.dump(new_df.to_dict(),open('movie_dict.pkl','wb'))
pickle.dump(similarity,open('similarity.pkl','wb'))
        
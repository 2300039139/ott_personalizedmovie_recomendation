from pymongo import MongoClient
import json
from app.models.movie import Movie

client = MongoClient('mongodb://localhost:27017')
db = client['ott_review_intelligence']

movies_collection = db['movies']

movie_doc = movies_collection.find_one({'analysis': {'$ne': None}})
if movie_doc:
    try:
        Movie(**movie_doc)
        print('Movie parsed successfully')
    except Exception as e:
        print('Exception parsing Movie with analysis:', e)
else:
    print('No movies with analysis!=None')

print('Testing bulk fallback:')
bulk_docs = list(db['bulk_movie_analysis'].find({'summary': {'$exists': True, '$ne': ''}}).limit(5))
for bulk in bulk_docs:
    bulk_title = bulk.get('movie_name', '')
    movie_doc = movies_collection.find_one({'title': {'$regex': f'^{bulk_title}$', '$options': 'i'}})
    if movie_doc:
        try:
            m = Movie(**movie_doc)
            print('Parsed bulk fallback movie:', bulk_title)
        except Exception as e:
            print('Failed to parse fallback movie:', bulk_title, e)


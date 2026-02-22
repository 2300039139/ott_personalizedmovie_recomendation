from pymongo import MongoClient

client = MongoClient('mongodb://localhost:27017')
db = client['ott_review_intelligence']

print('Movies count:', db['movies'].count_documents({}))
for doc in db['movies'].find({}).limit(5):
    title = doc.get('title')
    tmdb_id = doc.get('tmdb_id')
    analysis = doc.get('analysis') is not None
    print(f'Movie: {title} (ID: {tmdb_id}) (Analysis: {analysis})')

print('\nBulk analysis count:', db['bulk_movie_analysis'].count_documents({}))
for doc in db['bulk_movie_analysis'].find({}).limit(5):
    movie_name = doc.get('movie_name')
    print(f'Bulk Movie: {movie_name}')

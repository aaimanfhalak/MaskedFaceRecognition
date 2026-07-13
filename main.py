from insightface.app import FaceAnalysis   #"This imports the FaceAnalysis class from InsightFace."

print("Loading ArcFace model...")

app = FaceAnalysis()   #creating a face recognition object.

app.prepare(ctx_id=0)    #This loads the AI model into memory.(first time internet is required to download the model)

print("ArcFace model loaded successfully!")
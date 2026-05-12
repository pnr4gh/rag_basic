from django.db import models
import json

class DocumentChunk(models.Model):
    text = models.TextField()
    embedding = models.TextField()  # store as JSON

    def set_embedding(self, emb):
        self.embedding = json.dumps(emb)

    def get_embedding(self):
        return json.loads(self.embedding)
from transformers import pipeline

class Generator:
    def __init__(self, model_name='distilbert-base-cased-distilled-squad'):
        self.generator = pipeline('question-answering', model=model_name)

    def generate(self, query, context):
        prompt = {
            'question': query,
            'context': context
        }
        result = self.generator(prompt)
        return result['answer']
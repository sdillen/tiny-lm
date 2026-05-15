from tokenizer import BPETokenizer

text = """
Die Quantenmechanik ist eine fundamentale Theorie der Physik,
die das Verhalten von Materie und Energie auf atomarer und
subatomarer Ebene beschreibt.
"""

tokenizer = BPETokenizer()
tokenizer.train(text, 2500)

ids = tokenizer.encode(text.strip())
decoded = tokenizer.decode(ids)
print(decoded == text.strip())

tokenizer.save("./")
new_tokenizer = BPETokenizer()
new_tokenizer.load("./")

ids = tokenizer.encode(text.strip())
decoded = new_tokenizer.decode(ids)
print(decoded == text.strip())

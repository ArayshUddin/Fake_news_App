# download_nltk_resources.py
import nltk
import ssl

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Download all required NLTK resources
resources = ['punkt', 'stopwords', 'wordnet', 'omw-1.4', 'punkt_tab']

for resource in resources:
    try:
        nltk.download(resource, quiet=False)
        print(f"✓ Successfully downloaded {resource}")
    except Exception as e:
        print(f"✗ Failed to download {resource}: {e}")

print("\nAll NLTK resources downloaded. Now run main.py again.")
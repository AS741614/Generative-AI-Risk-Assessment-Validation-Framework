#!/bin/bash
source .venv/bin/activate
python -c "import genai_validator, os; print('venv active. openai:', bool(os.getenv('OPENAI_API_KEY')), '| google:', bool(os.getenv('GOOGLE_API_KEY')))"

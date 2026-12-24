#!/usr/bin/env bash
# Deployment on Google Colab.

COLAB_URL="https://colab.research.google.com/github/e1ghrib/darija-translator/blob/main/notebooks/DarijaMT_Deploy_Colab.ipynb"

deploy_on_colab() {              # nothing runs here: the notebook does the work
  title "DEPLOY ON GOOGLE COLAB"
  echo "The demo is deployed with a notebook on Google Colab (free GPU, no training). Open it in your browser:"
  echo
  echo "  $COLAB_URL"
  echo
  echo "1. Runtime > Change runtime type > T4 GPU, then Save."
  echo "2. Runtime > Run all."
  echo "3. Paste a Hugging Face token when step 2 asks (Read is enough)."
  echo "4. The public link appears under step 5. Keep the Colab tab open: the link stops with the session."
  echo
  echo "Step 2 has the repository (HF_REPO; chosen in this menu: $S_REPO)."
  echo "Step 3 uses the newest version. For another one, write it in VERSION, for example v1."
}

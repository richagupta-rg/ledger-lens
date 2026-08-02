# Dockerfile
#
# YEH FILE KYA KARTI HAI:
# Poore Ledger Lens app ko ek "container" mein package karti hai -- iska
# matlab hai app apne saare dependencies (Python version, libraries) ke
# saath ek self-contained unit ban jata hai, jo kisi bhi machine pe
# EXACTLY same tarike se chalega, chahe us machine pe Python installed ho
# ya na ho, ya alag version ho.
#
# WHY THIS MATTERS (resume/interview ke liye):
# "Works on my machine" problem solve karta hai -- reproducibility guarantee
# deta hai. Production deployments mein yeh standard practice hai.

# Base image -- ek lightweight Python 3.12 environment se start karte hain
FROM python:3.12-slim

# Container ke andar working directory set karte hain
WORKDIR /app

# Pehle sirf requirements.txt copy karte hain (poora code nahi) -- yeh
# Docker's LAYER CACHING ka fayda uthata hai: agar code badle but
# requirements na badle, Docker packages ko dobara install nahi karega,
# build fast hoga
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Ab poora project code copy karte hain
COPY . .

# Streamlit ka default port expose kar rahe hain
EXPOSE 8501

# Container start hone pe yeh command chalegi
CMD ["python", "-m", "streamlit", "run", "src/app.py", "--server.address=0.0.0.0"]
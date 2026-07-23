FROM python:3.11-slim

WORKDIR /app

# Install numpy and matplotlib — only deps needed
RUN pip install --no-cache-dir numpy==1.26.4 matplotlib==3.8.4

# Copy source
COPY test_masiv_q_learning.py     .
COPY test_masiv_sarsa.py          .
COPY test_masiv_expected_sarsa.py .
COPY genereaza_grafice_lucrare.py .
COPY entrypoint.sh                .

RUN chmod +x entrypoint.sh

# Output data and plots land in /app/output — mount a volume here on the server
RUN mkdir -p /app/output

ENTRYPOINT ["./entrypoint.sh"]

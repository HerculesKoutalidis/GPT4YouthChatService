# Use a lightweight Python base image
FROM public.ecr.aws/docker/library/python:3.10-slim

# Set the working directory inside the container
WORKDIR /app    
# Set PYTHONPATH so python can find the 'src' module from /app
ENV PYTHONPATH="${PYTHONPATH}:/app"

# Copy requirements and install them
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt


# Copy the rest of your app code and images
COPY . .

# Browser tab: show "GPT4Youth" and our icon from the first moment, before the
# app sets its own page title (Streamlit's built-in page says "Streamlit").
RUN STATIC="$(python -c 'import os, streamlit; print(os.path.join(os.path.dirname(streamlit.__file__), "static"))')" \
 && sed -i 's|<title>Streamlit</title>|<title>GPT4Youth</title>|' "$STATIC/index.html" \
 && python -c "import base64, sys; open(sys.argv[2], 'wb').write(base64.b64decode(open(sys.argv[1]).read()))" \
      src/ui/brand/favicon.png.b64 "$STATIC/favicon.png"

# Expose the Streamlit port
EXPOSE 8505

# Command to run the app
CMD ["streamlit", "run", "src/ui/chatbot_backend.py", "--server.port", "8505", "--server.address", "0.0.0.0"]
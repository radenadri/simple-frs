# Manual Setup Guide - Running Without Docker

This guide shows you how to run the DeepFace Recognition API directly on your system without Docker.

## 🔧 Prerequisites

### Python Requirements
- **Python 3.8+** (recommended: Python 3.11)
- **pip** package manager
- **venv** module (usually included with Python)

### System Dependencies

#### Ubuntu/Debian Linux
```bash
sudo apt-get update
sudo apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgthread-2.0-0 \
    python3-dev \
    build-essential
```

#### CentOS/RHEL/Fedora
```bash
sudo yum install -y \
    mesa-libGL \
    glib2 \
    libSM \
    libXext \
    libXrender \
    libgomp \
    python3-devel \
    gcc \
    gcc-c++
```

#### macOS
```bash
# Install Homebrew if not already installed
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install dependencies
brew install python@3.11
```

#### Windows
- Install Python from [python.org](https://python.org)
- Most dependencies are included, but consider using WSL2 for better compatibility

## 🚀 Quick Setup (Automated)

### Option 1: Using the Setup Script
```bash
# Clone the repository
git clone <your-repo-url>
cd face-recognition-api

# Run the automated setup script
python run_local.py
```

The script will:
- ✅ Check Python version compatibility
- 🐍 Create virtual environment
- 📦 Install all dependencies
- 📁 Create necessary directories
- 📝 Setup environment file
- 🚀 Start the application

## 🔧 Manual Setup (Step by Step)

### Step 1: Clone Repository
```bash
git clone <your-repo-url>
cd face-recognition-api
```

### Step 2: Create Virtual Environment
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Linux/macOS:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

### Step 3: Install Python Dependencies
```bash
# Upgrade pip
pip install --upgrade pip

# Install requirements
pip install -r requirements.txt
```

### Step 4: Create Directories
```bash
mkdir -p data logs temp test_images
```

### Step 5: Setup Environment File
```bash
# Copy example environment file
cp .env.example .env

# Or create a basic one
cat > .env << 'EOF'
DEBUG=true
DEV_MODE=true
HOST=0.0.0.0
PORT=8000
LOG_LEVEL=INFO
DATABASE_URL=sqlite+aiosqlite:///./data/face_recognition.db
CUDA_VISIBLE_DEVICES=-1
TF_CPP_MIN_LOG_LEVEL=2
DEFAULT_THRESHOLD=0.6
EOF
```

### Step 6: Run the Application
```bash
# Make sure virtual environment is activated
source venv/bin/activate  # Linux/macOS
# or
venv\Scripts\activate     # Windows

# Start the application
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## 🌐 Access the Application

Once running, the API will be available at:
- **Main API**: http://localhost:8000
- **Interactive Docs**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/health

## 🧪 Testing the Setup

### Method 1: Using the Test Client
```bash
# With virtual environment activated
python test_client.py
```

### Method 2: Using curl
```bash
# Health check
curl http://localhost:8000/health

# API documentation
curl http://localhost:8000/docs
```

### Method 3: Using the Example Script
```bash
# Add some test images to test_images/ directory first
python example_usage.py
```

## 🔧 Development Mode

For development with auto-reload:
```bash
# Start with development settings
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload --log-level debug
```

## 🐛 Troubleshooting

### Common Issues

#### 1. **ImportError: No module named 'cv2'**
```bash
pip install opencv-python-headless
```

#### 2. **TensorFlow CPU warnings**
```bash
# Add to your .env file
TF_CPP_MIN_LOG_LEVEL=2
CUDA_VISIBLE_DEVICES=-1
```

#### 3. **Permission denied errors**
```bash
# Make sure directories are writable
chmod -R 755 data logs temp
```

#### 4. **Port already in use**
```bash
# Change port in .env file
PORT=8001

# Or kill process using port 8000
# Linux/macOS:
sudo lsof -t -i:8000 | xargs kill -9

# Windows:
netstat -ano | findstr :8000
taskkill /PID <PID> /F
```

#### 5. **Virtual environment issues**
```bash
# Remove and recreate virtual environment
rm -rf venv
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

#### 6. **Database connection errors**
```bash
# Make sure data directory exists and is writable
mkdir -p data
chmod 755 data
```

## 📊 Performance Optimization

### For CPU-only VPS:
```bash
# Add to .env file
CUDA_VISIBLE_DEVICES=-1
TF_CPP_MIN_LOG_LEVEL=2
TF_ENABLE_ONEDNN_OPTS=0
DEEPFACE_MODEL=VGG-Face
DEEPFACE_DETECTOR=opencv
```

### Memory optimization:
```bash
# Limit TensorFlow memory growth
export TF_FORCE_GPU_ALLOW_GROWTH=true
```

## 🔄 Managing the Service

### Start the service:
```bash
source venv/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Stop the service:
```bash
# Press Ctrl+C in the terminal
```

### Restart the service:
```bash
# Stop with Ctrl+C, then run again
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## 📝 Production Deployment

For production deployment without Docker:

### 1. Use a process manager
```bash
# Install gunicorn
pip install gunicorn

# Run with gunicorn
gunicorn app.main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

### 2. Use systemd service (Linux)
```bash
# Create service file
sudo nano /etc/systemd/system/face-recognition-api.service

# Add configuration (see example below)
sudo systemctl enable face-recognition-api
sudo systemctl start face-recognition-api
```

### 3. Use nginx as reverse proxy
```bash
# Install nginx
sudo apt install nginx

# Configure nginx (see nginx config example)
sudo systemctl enable nginx
sudo systemctl start nginx
```

## 🔧 Environment Variables

Key environment variables for local development:

```bash
# Application
DEBUG=true
DEV_MODE=true
HOST=0.0.0.0
PORT=8000

# Database
DATABASE_URL=sqlite+aiosqlite:///./data/face_recognition.db

# CPU Optimization
CUDA_VISIBLE_DEVICES=-1
TF_CPP_MIN_LOG_LEVEL=2

# Face Recognition
DEFAULT_THRESHOLD=0.6
DEEPFACE_MODEL=VGG-Face
DEEPFACE_DETECTOR=opencv

# Logging
LOG_LEVEL=INFO
LOG_FILE=logs/app.log
```

## 📞 Support

If you encounter issues:
1. Check the troubleshooting section above
2. Ensure all dependencies are installed
3. Verify Python version compatibility
4. Check the logs in the `logs/` directory
5. Test with the provided example scripts

## 🚀 Next Steps

After successful setup:
1. Test the API with example images
2. Integrate with your application
3. Configure for production deployment
4. Set up monitoring and logging
5. Implement authentication if needed

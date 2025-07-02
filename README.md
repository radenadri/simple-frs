# hirevo-frs

A simple and efficient face recognition service built with FastAPI and DeepFace, optimized for CPU-only deployment on VPS.

## Features

- **Face Registration**: Register faces with unique person IDs
- **Face Recognition**: Identify registered faces from new images
- **Face Verification**: Compare two faces to verify if they belong to the same person
- **CPU Optimized**: Designed to run efficiently on CPU-only environments
- **RESTful API**: Clean and intuitive REST endpoints
- **Docker Support**: Easy deployment with Docker containers
- **SQLite Database**: Lightweight database for storing face embeddings

## API Endpoints

### Health Check
- `GET /health` - Check service health status

### Face Management
- `POST /api/v1/faces/register` - Register a new face
- `POST /api/v1/faces/recognize` - Recognize a face from registered faces
- `POST /api/v1/faces/verify` - Verify if two faces match
- `GET /api/v1/faces` - List all registered faces
- `DELETE /api/v1/faces/{person_id}` - Delete a registered face

## Installation

### Using Docker (Recommended)

1. Clone the repository:
```bash
git clone <repository-url>
cd face-recognition-api
```

2. Build and run with Docker Compose:
```bash
docker-compose up --build
```

The API will be available at `http://localhost:8000`

### Manual Installation

1. Install Python 3.11+
2. Install system dependencies:
```bash
sudo apt-get update
sudo apt-get install libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1
```

3. Install Python dependencies:
```bash
pip install -r requirements.txt
```

4. Run the application:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Usage Examples

### 1. Register a Face

```bash
curl -X POST "http://localhost:8000/api/v1/faces/register" \
     -H "Content-Type: application/json" \
     -d '{
       "person_id": "john_doe",
       "name": "John Doe",
       "image": "base64_encoded_image_string"
     }'
```

### 2. Recognize a Face

```bash
curl -X POST "http://localhost:8000/api/v1/faces/recognize" \
     -H "Content-Type: application/json" \
     -d '{
       "image": "base64_encoded_image_string",
       "threshold": 0.6
     }'
```

### 3. Verify Two Faces

```bash
curl -X POST "http://localhost:8000/api/v1/faces/verify" \
     -H "Content-Type: application/json" \
     -d '{
       "image1": "base64_encoded_image1_string",
       "image2": "base64_encoded_image2_string"
     }'
```

### 4. List Registered Faces

```bash
curl -X GET "http://localhost:8000/api/v1/faces"
```

### 5. Delete a Face

```bash
curl -X DELETE "http://localhost:8000/api/v1/faces/john_doe"
```

## Python Client Example

```python
import requests
import base64

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

# Register a face
image_base64 = encode_image("path/to/image.jpg")
response = requests.post(
    "http://localhost:8000/api/v1/faces/register",
    json={
        "person_id": "john_doe",
        "name": "John Doe",
        "image": image_base64
    }
)
print(response.json())

# Recognize a face
test_image_base64 = encode_image("path/to/test_image.jpg")
response = requests.post(
    "http://localhost:8000/api/v1/faces/recognize",
    json={
        "image": test_image_base64,
        "threshold": 0.6
    }
)
print(response.json())
```

## Configuration

### Environment Variables

- `DATABASE_URL`: SQLite database URL (default: `sqlite+aiosqlite:///./face_recognition.db`)
- `CUDA_VISIBLE_DEVICES`: Set to `-1` for CPU-only mode
- `TF_CPP_MIN_LOG_LEVEL`: TensorFlow logging level (default: `2`)

### Model Configuration

The service uses the following DeepFace configuration optimized for CPU:

- **Model**: VGG-Face (lightweight and fast)
- **Detector**: OpenCV (efficient face detection)
- **Distance Metric**: Cosine distance
- **Default Threshold**: 0.6

## Performance Optimization

### CPU Optimization Features

1. **Lightweight Models**: Uses VGG-Face model for better CPU performance
2. **Image Preprocessing**: Automatically resizes large images
3. **Efficient Detection**: Uses OpenCV for fast face detection
4. **Memory Management**: Stores only face embeddings, not raw images
5. **Async Processing**: Non-blocking API endpoints

### Resource Requirements

- **RAM**: Minimum 2GB, recommended 4GB+
- **CPU**: Any modern multi-core CPU
- **Storage**: Minimal (only stores face embeddings)
- **Network**: Standard HTTP/HTTPS

## Testing

Use the provided test client to test the API:

```bash
python test_client.py
```

Make sure to modify the image paths in the test file before running.

## API Documentation

Once the service is running, you can access:

- **Interactive API docs**: http://localhost:8000/docs
- **ReDoc documentation**: http://localhost:8000/redoc
- **OpenAPI JSON**: http://localhost:8000/openapi.json

## Error Handling

The API provides detailed error responses:

```json
{
  "detail": "No face detected in the image"
}
```

Common error scenarios:
- Invalid base64 image data
- No face detected in image
- Multiple faces detected (uses first face)
- Person ID not found
- Database connection issues

## Security Considerations

1. **Input Validation**: All inputs are validated using Pydantic models
2. **File Size Limits**: Images are automatically resized for performance
3. **Rate Limiting**: Consider adding rate limiting for production use
4. **Authentication**: Add authentication middleware for production deployment

## Deployment Notes

### Production Deployment

1. Use a reverse proxy (Nginx) for better performance
2. Add rate limiting and authentication
3. Use a persistent volume for the database
4. Monitor resource usage and scale accordingly
5. Consider using a more robust database for high-traffic scenarios

### VPS Deployment

The service is optimized for VPS deployment:

- No GPU requirements
- Minimal resource usage
- Easy Docker deployment
- SQLite database (no external dependencies)

## Troubleshooting

### Common Issues

1. **"No face detected"**: Ensure images contain clear, visible faces
2. **High memory usage**: Reduce image sizes or restart the service
3. **Slow recognition**: Check CPU usage and consider upgrading hardware
4. **Database errors**: Ensure write permissions for the database file

### Logs

Check application logs for detailed error information:

```bash
docker-compose logs -f face-recognition-api
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review the API documentation
3. Create an issue in the repository

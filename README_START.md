# How to Start the Translation Server

## Quick Start

1. **Open PowerShell or Command Prompt**
2. **Navigate to the TransDocs folder:**
   ```
   cd C:\Users\airot\OneDrive\Desktop\Docxtrans\TransDocs
   ```

3. **Start the server:**
   ```
   python transdoc_app.py
   ```

4. **Look for this message:**
   ```
   ============================================================
   TransDocs Translation Server Starting...
   ============================================================
   Server running at: http://127.0.0.1:5000
   Also accessible at: http://localhost:5000
   ============================================================
   ```

5. **Open your browser and go to:**
   - http://localhost:5000
   - OR http://127.0.0.1:5000

## Alternative: Double-click start_server.bat

Just double-click the `start_server.bat` file in the TransDocs folder.

## Troubleshooting

### "This site can't be reached"

1. **Check if the server is running:**
   - Look at the terminal/command prompt window
   - You should see "Running on http://127.0.0.1:5000"
   - If you see an error, share it

2. **Check the port:**
   - If port 5000 is busy, the server will try port 5001
   - Check the terminal output for the actual port number
   - Use that port in your browser URL

3. **Make sure Python is installed:**
   ```
   python --version
   ```

4. **Check if Flask is installed:**
   ```
   pip install flask werkzeug python-docx requests langdetect
   ```

5. **Try stopping and restarting:**
   - Press `Ctrl+C` in the terminal to stop the server
   - Wait a few seconds
   - Run `python transdoc_app.py` again

## Common Issues

- **Port already in use:** The server will automatically try port 5001
- **Module not found:** Run `pip install -r requirements.txt` (if you have one) or install packages individually
- **Permission denied:** Make sure you have write permissions in the TransDocs folder




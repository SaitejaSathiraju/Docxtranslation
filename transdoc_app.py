from flask import Flask, render_template, request, redirect, url_for, send_file, jsonify, flash, session
from werkzeug.utils import secure_filename
import transdoc
import os
import requests
import traceback

app = Flask(__name__)
app.secret_key = 'your_secret_key_change_this_in_production'

# Configure upload folder and allowed extensions
UPLOAD_FOLDER = 'uploads/'
OUTPUT_FOLDER = 'outputs/'
ALLOWED_EXTENSIONS = {'docx'}

# Ollama API configuration
# For standard Ollama (no token needed): http://localhost:11434/api/tags
# For Open-WebUI (token required): http://<host>:3000/ollama/api/tags
OLLAMA_BASE_URL = os.environ.get('OLLAMA_BASE_URL', 'http://localhost:11434')
OLLAMA_MODELS_ENDPOINT = f'{OLLAMA_BASE_URL}/api/tags'

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER

# Ensure the upload and output directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/api/models', methods=['GET'])
def get_models():
    """Fetch available Ollama models"""
    try:
        # Try standard Ollama endpoint (no auth)
        response = requests.get(OLLAMA_MODELS_ENDPOINT, timeout=5)
        if response.status_code == 200:
            data = response.json()
            models = [model['name'] for model in data.get('models', [])]
            return jsonify({'models': models, 'success': True})
    except Exception as e:
        pass
    
    # Return common models as fallback
    common_models = [
        'llama3.2', 'llama3.1', 'llama3', 'llama2',
        'mistral', 'mixtral', 'gemma', 'phi3',
        'qwen', 'neural-chat', 'starling-lm', 'codellama',
        'deepseek-coder', 'glm4', 'yi'
    ]
    return jsonify({'models': common_models, 'success': False, 'note': 'Using default models. Configure OLLAMA_BASE_URL to fetch from your Ollama instance.'})

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        try:
            # Get form data
            file = request.files['input_file']
            target_lang = request.form.get('target_lang', '').strip()
            src_lang = request.form.get('src_lang', None)
            if src_lang:
                src_lang = src_lang.strip()
                if not src_lang:
                    src_lang = None
            api_token = request.form.get('api_token', '').strip()  # Make optional for standard Ollama
            model = request.form.get('model', 'llama3.2').strip()
            translation_method = request.form.get('translation_method', 'auto').strip()
            google_api_key = request.form.get('google_api_key', '').strip()
            
            # Store synonym API config in session for preview
            session['synonym_api_type'] = request.form.get('synonym_api_type', 'ollama').strip()
            session['synonym_model'] = request.form.get('synonym_model', 'llama3.2').strip()
            session['synonym_endpoint'] = request.form.get('synonym_endpoint', 'http://localhost:11434/api/generate').strip()
            session['synonym_api_key'] = request.form.get('synonym_api_key', '').strip()
            session['target_lang'] = target_lang  # Store for synonyms API
            
            # Store transliteration API config (use same as synonym config for now)
            session['transliteration_api_type'] = request.form.get('synonym_api_type', 'ollama').strip()
            session['transliteration_model'] = request.form.get('synonym_model', 'llama3.2').strip()
            session['transliteration_endpoint'] = request.form.get('synonym_endpoint', 'http://localhost:11434/api/generate').strip()
            session['transliteration_api_key'] = request.form.get('synonym_api_key', '').strip()

            # Validate inputs
            if not file or file.filename == '':
                flash('Please select a file to translate.', 'error')
                return render_template('upload.html')
            
            if not target_lang:
                flash('Please select a target language.', 'error')
                return render_template('upload.html')

            if not allowed_file(file.filename):
                flash('Invalid file type. Please upload a .docx file.', 'error')
                return render_template('upload.html')

            filename = secure_filename(file.filename)
            input_filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            output_filename = f"translated_{filename}"
            output_filepath = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
            
            # Save uploaded file
            file.save(input_filepath)
            app.logger.info(f"File saved to {input_filepath}")

            # Call your translation function here with context-aware batch processing
            # Batch size of 3 paragraphs provides good context while maintaining performance
            batch_size = int(request.form.get('batch_size', 3))
            
            app.logger.info(f"Starting translation: {input_filepath} -> {output_filepath}")
            app.logger.info(f"Model: {model}, Target: {target_lang}, Source: {src_lang}, Method: {translation_method}")
            if translation_method == 'google':
                app.logger.info(f"Google API key provided: {'Yes' if google_api_key else 'No'}")
            
            transdoc.process_document(input_filepath, output_filepath, model, target_lang, api_token, src_lang, batch_size, translation_method, google_api_key)

            # Check if output file was created
            if not os.path.exists(output_filepath):
                flash('Translation failed: Output file was not created. Check the logs for details.', 'error')
                return render_template('upload.html')

            app.logger.info(f"Translation completed successfully: {output_filepath}")
            # Redirect to preview instead of direct download
            return redirect(url_for('preview_document', filename=output_filename))

        except Exception as e:
            app.logger.error(f"Error during translation: {str(e)}")
            app.logger.error(traceback.format_exc())
            flash(f'Translation failed: {str(e)}. Please check the console/logs for details.', 'error')
            return render_template('upload.html')

    return render_template('upload.html')

@app.route('/preview/<filename>')
def preview_document(filename):
    """Preview the translated document with structure and synonyms"""
    try:
        filepath = os.path.join(app.config['OUTPUT_FOLDER'], filename)
        if not os.path.exists(filepath):
            flash(f'File {filename} not found. Translation may have failed.', 'error')
            return redirect(url_for('upload_file'))
        
        # Extract document structure
        structure = transdoc.extract_document_structure(filepath)
        if not structure:
            flash('Error extracting document structure.', 'error')
            return redirect(url_for('upload_file'))
        
        # Get synonym config from session (with defaults)
        synonym_config = {
            'api_type': session.get('synonym_api_type', 'ollama'),
            'model': session.get('synonym_model', 'llama3.2'),
            'endpoint': session.get('synonym_endpoint', 'http://localhost:11434/api/generate'),
            'api_key': session.get('synonym_api_key', ''),
            'language': session.get('target_lang', 'te')
        }
        
        # Get transliteration config from session (with defaults)
        # If not in session, use synonym config as fallback
        synonym_api_type = session.get('synonym_api_type', 'ollama')
        synonym_model = session.get('synonym_model', 'llama3.2')
        synonym_endpoint = session.get('synonym_endpoint', 'http://localhost:11434/api/generate')
        synonym_api_key = session.get('synonym_api_key', '')
        target_lang = session.get('target_lang', 'te')
        
        transliteration_config = {
            'api_type': session.get('transliteration_api_type', synonym_api_type),
            'model': session.get('transliteration_model', synonym_model),
            'endpoint': session.get('transliteration_endpoint', synonym_endpoint),
            'api_key': session.get('transliteration_api_key', synonym_api_key),
            'target_lang': target_lang
        }
        
        return render_template('preview.html', filename=filename, structure=structure, 
                               synonym_config=synonym_config, transliteration_config=transliteration_config)
    except Exception as e:
        app.logger.error(f"Error previewing document: {str(e)}")
        app.logger.error(traceback.format_exc())
        flash(f'Error previewing document: {str(e)}', 'error')
        return redirect(url_for('upload_file'))

@app.route('/api/synonyms', methods=['POST'])
def get_synonyms():
    """API endpoint to get context-aware synonyms for a word"""
    try:
        data = request.json
        word = data.get('word', '').strip()
        language = data.get('language', 'te')
        context = data.get('context', '').strip()  # Get context from request
        synonym_api_type = data.get('synonym_api_type', 'ollama')
        synonym_model = data.get('synonym_model', 'llama3.2')
        synonym_endpoint = data.get('synonym_endpoint', 'http://localhost:11434/api/generate')
        synonym_api_key = data.get('synonym_api_key', '')
        
        if not word:
            return jsonify({'error': 'Word is required'}), 400
        
        synonyms = transdoc.get_synonyms(
            word, language, context, synonym_api_type, synonym_model, 
            synonym_endpoint, synonym_api_key
        )
        
        return jsonify({'synonyms': synonyms, 'word': word})
    except Exception as e:
        app.logger.error(f"Error getting synonyms: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/transliterate', methods=['POST'])
def transliterate():
    """API endpoint to transliterate English text to target language script"""
    try:
        data = request.json
        text = data.get('text', '').strip()
        target_lang = data.get('target_lang', 'te')
        
        # Use synonym config (same as synonyms API)
        transliteration_api_type = data.get('transliteration_api_type', data.get('synonym_api_type', 'ollama'))
        transliteration_model = data.get('transliteration_model', data.get('synonym_model', 'llama3.2'))
        transliteration_endpoint = data.get('transliteration_endpoint', data.get('synonym_endpoint', 'http://localhost:11434/api/generate'))
        transliteration_api_key = data.get('transliteration_api_key', data.get('synonym_api_key', ''))
        
        if not text:
            return jsonify({'error': 'Text is required'}), 400
        
        transliterated = transdoc.transliterate_text(
            text, target_lang, transliteration_api_type, transliteration_model,
            transliteration_endpoint, transliteration_api_key
        )
        
        return jsonify({'transliterated': transliterated, 'original': text})
    except Exception as e:
        app.logger.error(f"Error transliterating text: {str(e)}")
        app.logger.error(traceback.format_exc())
        return jsonify({'error': str(e)}), 500

@app.route('/api/save-edits', methods=['POST'])
def save_edits():
    """Save edited content from preview back to document"""
    try:
        data = request.json
        filename = data.get('filename')
        if not filename:
            return jsonify({'error': 'Filename is required'}), 400
        
        filepath = os.path.join(app.config['OUTPUT_FOLDER'], filename)
        if not os.path.exists(filepath):
            return jsonify({'error': 'File not found'}), 404
        
        edited_paragraphs = data.get('paragraphs', [])
        edited_tables = data.get('tables', [])
        edited_headers = data.get('headers', [])
        edited_footers = data.get('footers', [])
        
        success = transdoc.update_document_with_edits(
            filepath, edited_paragraphs, edited_tables, edited_headers, edited_footers
        )
        
        if success:
            return jsonify({'success': True, 'message': 'Document updated successfully'})
        else:
            return jsonify({'error': 'Failed to update document'}), 500
    except Exception as e:
        app.logger.error(f"Error saving edits: {str(e)}")
        app.logger.error(traceback.format_exc())
        return jsonify({'error': str(e)}), 500

@app.route('/downloads/<filename>')
def download_file(filename):
    try:
        filepath = os.path.join(app.config['OUTPUT_FOLDER'], filename)
        if not os.path.exists(filepath):
            flash(f'File {filename} not found. Translation may have failed.', 'error')
            return redirect(url_for('upload_file'))
        return send_file(filepath, as_attachment=True, download_name=filename)
    except Exception as e:
        app.logger.error(f"Error downloading file: {str(e)}")
        flash(f'Error downloading file: {str(e)}', 'error')
        return redirect(url_for('upload_file'))

if __name__ == '__main__':
    # Run on all interfaces (0.0.0.0) so it's accessible
    # Use port 5000, or check if it's available
    import socket
    
    def is_port_in_use(port):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            return s.connect_ex(('localhost', port)) == 0
    
    port = 5000
    if is_port_in_use(port):
        print(f"Port {port} is already in use. Trying port 5001...")
        port = 5001
    
    print(f"\n{'='*60}")
    print(f"TransDocs Translation Server Starting...")
    print(f"{'='*60}")
    print(f"Server running at: http://127.0.0.1:{port}")
    print(f"Also accessible at: http://localhost:{port}")
    print(f"{'='*60}\n")
    
    try:
        # Use use_reloader=False to prevent connection resets during translation
        # Keep debug=True for error messages but disable auto-reload
        app.run(host='127.0.0.1', port=port, debug=True, use_reloader=False)
    except Exception as e:
        print(f"Error starting server: {e}")
        print("Trying alternative port...")
        app.run(host='127.0.0.1', port=5001, debug=True, use_reloader=False)

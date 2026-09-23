import os
import subprocess

# Set your directory containing .alaw files
alaw_dir = '../corpus/AST isiZulu-isiZulu/speech/alaw'
output_format = 'wav'  # Change to 'mp3' if you want mp3 output

for filename in os.listdir(alaw_dir):
    if filename.endswith('.alaw'):
        input_path = os.path.join(alaw_dir, filename)
        output_path = os.path.join(
            alaw_dir.replace('alaw', output_format),
            filename.replace('.alaw', f'.{output_format}')
        )
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        # ffmpeg command for conversion
        cmd = [
            'ffmpeg',
            '-y',  # Overwrite output files without asking
            '-f', 'alaw',
            '-ar', '8000',  # 8kHz sample rate, adjust if needed
            '-i', input_path,
            output_path
        ]
        print(f'Converting {input_path} to {output_path}...')
        subprocess.run(cmd, check=True)

print('Conversion complete.')
import { VideoImageClassification } from './predict.js'

export async function render(container, utils) {
    const html = `
        <div class="container">
            <div class="row mb-3">
                <div class="col-md-12">
                    <h2>Webcamera</h2>
                </div>
            </div>

            <div class="image-container">
                <div class="canvas-container">
                    <canvas id="canvas" class="d-block mx-auto" style="max-width: 80%; max-height: 60%;"></canvas>
                </div>
            </div>
        </div>
        <video id="video" hidden width="640" height="480" autoplay></video>
    `;
    container.innerHTML = html;
    try{
        const video = document.getElementById('video');
        const canvas = document.getElementById('canvas');
        const stream = await navigator.mediaDevices.getUserMedia({
            video: true,
        });
        video.srcObject = stream;
        stream.getVideoTracks()[0].addEventListener('ended', () => {
            alert('A képernyő megosztás leállt.');
        });
        video.onloadedmetadata = () => {
                    canvas.width = video.videoWidth;
                    canvas.height = video.videoHeight;
                    VideoImageClassification(video, canvas);
                };

    } catch (err){
        console.error('Hiba a képernyő megosztás közben:', err);
    }
}
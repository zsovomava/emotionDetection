import { ImageClassifiation } from './predict.js'

export function render(container, utils) {
    const html = `
        <div class="container">
            <div class="row mb-3">
                <div class="col-md-6">
                    <h2>Kép feltöltés</h2>
                </div>
                <div class="col-md-6">
                    <input type="file" id="fileInput" accept="image/*" class="form-control">
                </div>
            </div>

            <div id="preview" 
                 class="d-flex justify-content-center align-items-center border bg-light" 
                 style="height: 70vh;">
                <span class="text-muted">Nincs feltöltött kép</span>
            </div>
        </div>
    `;
    container.innerHTML = html;

    const fileInput = document.getElementById('fileInput');
    const preview = document.getElementById('preview');
    fileInput.addEventListener('change', () => {
        const file = fileInput.files[0];
        if (file) {
                let img = new Image();
                img.src = URL.createObjectURL(file);
                img.onload = () => {
                    let mat = cv.imread(img);
                    ImageClassifiation(mat).then(result => {
                        const canvas = document.createElement('canvas');
                        cv.imshow(canvas, mat);
                        preview.innerHTML = '';
                        preview.appendChild(canvas);
                    });
                };
        }
    });
}

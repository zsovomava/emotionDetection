export async function ImageClassifiation(imgElement) {
    let { faceMats, faceRects } = await FindFaces(imgElement);

    if (faceMats.length === 0) {
        console.log("Nincs arc a képen.");
        return;
    }
    let results = await CommunicationWithServer(faceMats);
    let emotionsForFaces = [];
    results.forEach(probabilities => {
        let maxIdx = probabilities.indexOf(Math.max(...probabilities));
        emotionsForFaces.push(maxIdx);
    });
    return ColoringPicture(imgElement, faceRects, emotionsForFaces);
}

export async function VideoImageClassification(video, canvas) { 
    if (typeof cv === 'undefined') {
        console.error('OpenCV.js nincs betöltve!');
        return;
    }

    const tempCanvas = document.createElement('canvas');
    const tempCtx = tempCanvas.getContext('2d');

    let idx = 0;
    let emotionsForFaces = [];
    let faceRects = [];

    let animationId = null;

    function processFrame() {
        console.log(Date.now() + ' processFrame start #' + idx)
        try {
            if (video.videoWidth === 0 || video.videoHeight === 0) {
                requestAnimationFrame(processFrame);
                return;
            }

            // Forrás frame kirajzolása ideiglenes canvasra
            tempCanvas.width = video.videoWidth;
            tempCanvas.height = video.videoHeight;
            tempCtx.drawImage(video, 0, 0, tempCanvas.width, tempCanvas.height);

            // Csak minden 15. képkockát dolgozunk fel
            if (idx % 150 === 0) {
                console.log('calling FindFaces')
                FindFaces(tempCanvas).then(({ faceMats, faceRects: faceRectsTmp }) => {
                    CommunicationWithServer(faceMats).then(results => {
                        emotionsForFaces = [];
                        results.forEach(probabilities => {
                            let maxIdx = probabilities.indexOf(Math.max(...probabilities));
                            emotionsForFaces.push(maxIdx);
                        });
                        faceRects = faceRectsTmp;
                    });
                });                
            }

            // ⚙️ Canvas → Mat átalakítás, majd színezés és megjelenítés
            const src = cv.imread(tempCanvas);
            ColoringPicture(src, faceRects, emotionsForFaces);
            cv.imshow(canvas, src);
            src.delete();

            idx++;
        } catch (err) {
            console.error('Error processing frame:', err);
        }

        animationId = requestAnimationFrame(processFrame);
    }

    processFrame();
}



async function FindFaces(imgElement){
    console.log(Date.now() + ' Findfaces start')
    // Ha HTML elemet kaptunk (canvas, img, video), előbb konvertáljuk Mat-tá
    let src;
    if (imgElement instanceof HTMLCanvasElement ||
        imgElement instanceof HTMLImageElement ||
        imgElement instanceof HTMLVideoElement) {
        src = cv.imread(imgElement);
    } else if (imgElement instanceof cv.Mat) {
        src = imgElement;
    } else {
        throw new Error("FindFaces: nem támogatott bemenet típus");
    }

    let gray = new cv.Mat();
    cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY, 0);
    
    let faces = new cv.RectVector();
    let faceCascade = new cv.CascadeClassifier();    
    faceCascade.load('haarcascade_frontalface_default.xml');

    let msize = new cv.Size(0, 0);
    faceCascade.detectMultiScale(gray, faces, 1.1, 3, 0, msize, msize);

    let faceMats = [];
    let faceRects = [];

    for (let i = 0; i < faces.size(); ++i) {
        let rect = faces.get(i);
        let faceMat = gray.roi(rect);
        faceMats.push(faceMat);
        faceRects.push({x: rect.x, y: rect.y, width: rect.width, height: rect.height});
    }
    console.log(Date.now() + ' Findfaces end')
    return { faceMats, faceRects };
}


function ColoringPicture(image, facesPlace, emotions) {
    console.log('ColoringPicture start')
    for (let i = 0; i < facesPlace.length; i++) {
        let f = facesPlace[i];
        let emotion = emotions[i];

        if (!EmotionColors.hasOwnProperty(emotion)) {
            console.warn(`Unknown emotion: ${emotion}`);
            continue;
        }

        let colorInfo = EmotionColors[emotion];
        let color = colorInfo.color;
        let label = colorInfo.label;

        // Színes átlátszó overlay a kiválasztott arcterületre
        let rect = new cv.Rect(f.x, f.y, f.width, f.height);
        let roi = image.roi(rect);
        let colorMat = new cv.Mat(roi.rows, roi.cols, roi.type(), color);

        cv.addWeighted(roi, 0.7, colorMat, 0.3, 0, roi);

        // 🧹 Felszabadítás
        colorMat.delete();
        roi.delete();

        // Felirat kirajzolása
        let fontSize = 0.7;
        let thickness = 1;
        let textHeight = fontSize * 25;
        
        let textX = f.x;
        let textY = f.y - 10;
        
        // Ha a felirat kilógna a kép tetejéről, tegyük alulra
        if (textY - textHeight < 0) {
            textY = f.y + f.height + textHeight + 10;
        }

        cv.putText(
            image,
            label,
            new cv.Point(textX, textY),
            cv.FONT_HERSHEY_SIMPLEX,
            fontSize,
            new cv.Scalar(255, 0, 0),
            thickness,
            cv.LINE_8
        );
    }

    return image;
}


async function CommunicationWithServer(faceMats){
    console.log('--------------------------CommunicationWithServer starts')
    let formData = new FormData();
    for (let i = 0; i < faceMats.length; i++) {
        let resized = new cv.Mat();
        cv.resize(faceMats[i], resized, new cv.Size(48, 48), 0, 0, cv.INTER_AREA);
        
        let data = new Uint8Array(resized.data);
        let blob = new Blob([data], { type: "application/octet-stream" });
        formData.append("files", blob, `image_${i}.raw`);
    }
    
    faceMats.forEach(mat => mat.delete());
    let results;
    try {
        console.log('before fetch')
        const response = await fetch("http://127.0.0.1:5000/api/classify", {
            method: "POST",
            body: formData
        });
        console.log('after fetch')

        const json = await response.json(); 
        results = json.result;

    } catch (err) {
        console.error("Hiba a POST hívás közben:", err);
    }
    console.log(results);
    console.log('--------------------------CommunicationWithServer end')
    return results;
}

const EmotionColors = Object.freeze({
    0: { color: new cv.Scalar(255, 0, 0), label: "Duhos" },        // Piros (BGR)
    1: { color: new cv.Scalar(128, 0, 128), label: "Undorodott" }, // Lila
    2: { color: new cv.Scalar(255, 255, 0), label: "Ijedt" },      // Sárga (BGR)
    3: { color: new cv.Scalar(0, 255, 0), label: "Boldog" },       // Zöld
    4: { color: new cv.Scalar(192, 192, 192), label: "Semleges" }, // Szürke
    5: { color: new cv.Scalar(0, 0, 255), label: "Szomoru" },      // Kék (BGR)
    6: { color: new cv.Scalar(0, 255, 255), label: "Meglepett" }   // Cián (BGR)
});
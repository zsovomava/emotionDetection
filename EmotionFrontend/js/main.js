let utils = new Utils('errorMessage');
utils.loadOpenCv(() => {
        let faceCascadeFile = 'haarcascade_frontalface_default.xml';
        utils.createFileFromUrl(faceCascadeFile, faceCascadeFile, () => {
    });
});
const mainContainer = document.querySelector('.main-container');

// Menü gombok
const menuItems = document.querySelectorAll('.nav-link');
menuItems.forEach(item => {
    item.addEventListener('click', async (e) => {
        e.preventDefault();
        const page = e.target.textContent.toLowerCase().replace(/\s+/g, '-');;
        // Törli a meglévő tartalmat
        mainContainer.innerHTML = '';

        try {
            const module = await import(`./${page}.js`);
            module.render(mainContainer, utils);
        } catch (err) {
            mainContainer.innerHTML = `<p>The page doesn't found</p>`;
            console.error(err);
        }
    });
});

// Back to Top Button
document.addEventListener("DOMContentLoaded", function () {
    const topButton = document.getElementById("top-button");
    if (topButton) {
        topButton.addEventListener("click", function () {
            window.scrollTo({
                top: 0,
                behavior: "smooth"
            });
        });
    }
});
(() => {
    const selector = document.querySelector(".nomad-doc-versions");
    const details = selector.querySelector("details");
    const page = selector.dataset.page;
    for (const link of selector.querySelectorAll("a[data-version]")) {
        if (window.nomadVersionPages?.[link.dataset.version]?.includes(page)) {
            const destination = new URL(page, link.href);
            const updateLink = () => {
                destination.hash = location.hash;
                destination.search = location.search;
                link.href = destination.href;
            };
            updateLink();
            window.addEventListener("hashchange", updateLink);
        }
    }

    details.addEventListener("keydown", (event) => {
        if (event.key === "Escape" && details.open) {
            details.open = false;
            details.querySelector("summary").focus();
            event.stopPropagation();
        }
    });

    document.addEventListener("click", (event) => {
        if (!details.contains(event.target)) details.open = false;
    });
    details.addEventListener("focusout", (event) => {
        // WebKit can clear focus on pointer-down before the link receives its click.
        if (event.relatedTarget && !details.contains(event.relatedTarget)) {
            details.open = false;
        }
    });
})();

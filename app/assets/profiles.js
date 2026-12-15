export default function ({parentElement, data, setStateValue}) {
    const root = parentElement.querySelector(".picker");
    if (root.dataset.ready) return;
    root.dataset.ready = "true";
    const activeKey = "pawguide.active.v1";
    const prefix = "pawguide.journal.v1.";
    const demo = {id: data.demo, name: "Mochi"};
    const find = selector => root.querySelector(selector);
    const form = find("form");
    const list = find("select");
    const add = find(".add");
    const notice = find(".notice");

    function message(text) {
        notice.textContent = text;
        notice.hidden = !text;
    }
    function showForm(open) {
        form.hidden = !open;
        add.setAttribute("aria-expanded", String(open));
        if (open) form.elements.name.focus();
        else form.reset();
    }
    function refreshList(active) {
        list.replaceChildren(new Option("Choose a puppy", ""));
        for (const key of Object.keys(localStorage).filter(key => key.startsWith(prefix)).sort()) {
            list.add(new Option(localStorage.getItem(key), key.slice(prefix.length)));
        }
        list.value = active === demo.id ? "" : active || "";
        find(".switch").hidden = list.length < 2;
    }
    function select(id) {
        const name = id === demo.id ? demo.name : localStorage.getItem(prefix + id);
        if (!name) return;
        localStorage.setItem(activeKey, id);
        refreshList(id);
        showForm(false);
        message("");
        setStateValue("profile", {id, name});
    }
    function storageError() {
        message("Your browser could not save this journal. Allow site storage or explore Mochi’s sample.");
    }
    find(".sample").onclick = () => {
        try {select(demo.id);}
        catch {showForm(false); setStateValue("profile", demo);}
    };
    add.onclick = () => showForm(form.hidden);
    find(".cancel").onclick = () => {showForm(false); add.focus();};
    list.onchange = () => {try {select(list.value);} catch {storageError();}};
    form.onsubmit = event => {
        event.preventDefault();
        const name = form.elements.name.value.trim();
        if (!name) {form.elements.name.focus(); return;}
        try {
            const existing = form.elements.existing.value.trim();
            if (existing === demo.id) {message("Use Explore Mochi’s journal to view the sample."); return;}
            // getRandomValues also works on the public HTTP demo's origin.
            const id = existing || "dog_" + Array.from(crypto.getRandomValues(new Uint8Array(16)),
                byte => byte.toString(16).padStart(2, "0")).join("");
            localStorage.setItem(prefix + id, name);
            select(id);
        } catch {storageError();}
    };
    try {
        const active = localStorage.getItem(activeKey);
        refreshList(active);
        if (active) select(active);
    } catch {storageError();}
}

"""What the admin does: health, alerts, backups, accounts, the change log."""
from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import RedirectResponse

from .. import security
from ..database import list_backups
from ..monitoring import percentile
from ..pages import admin_form, admin_only, render
from ..repositories import System, Users

router = APIRouter(prefix="/admin", include_in_schema=False)


def system_page(request, error="", status_code=200, done=""):
    state = request.app.state
    seen = state.metrics.recent(60)
    photo = [d for s, d in state.metrics.recent(60, "photo search") if s < 400]
    text = [d for s, d in state.metrics.recent(60, "text search") if s < 400]
    with state.db.reading() as conn:
        alerts, audit, users = System(conn).alerts(limit=15), System(conn).audit(25), Users(conn).all()
    backups = [(p.name, round(p.stat().st_size / 1e6, 1)) for p in list_backups(state.settings.backup_dir)]
    return render(
        request, "staff/system.html", status_code, error=error, done=done, alerts=alerts, audit=audit, users=users,
        backups=backups, models=state.engines.ready(), uptime_h=state.metrics.uptime() / 3600,
        n_requests=len(seen), n_errors=sum(s >= 500 for s, _ in seen), db_version=state.db.version(),
        photo_p95=percentile(photo, 0.95), n_photo=len(photo), text_p95=percentile(text, 0.95), n_text=len(text))


@router.get("/system", name="system page")
def system(request: Request, done: str = "", user=Depends(admin_only)):
    return system_page(request, done=done if done in ("backup", "user", "password") else "")


@router.post("/backup", name="make backup")
def make_backup(request: Request, user=Depends(admin_form)):
    state = request.app.state
    file = state.db.backup(state.settings.backup_dir, state.settings.backups_kept)
    with state.db.writing() as conn:
        System(conn).log(user["user_id"], "backup", "database", file.name)
    return RedirectResponse("/admin/system?done=backup#backups", 303)


@router.post("/users", name="add user")
def add_user(request: Request, username: str = Form(..., max_length=40), password: str = Form(..., max_length=200),
             role: str = Form(..., pattern="^(staff|admin)$"), user=Depends(admin_form)):
    username = username.strip()
    problem = security.password_problem(password, username)
    if not (3 <= len(username) <= 40 and username.replace("_", "").replace(".", "").isalnum()):
        problem = "The user name needs 3 to 40 letters, digits, dots or underscores."
    if problem:
        return system_page(request, problem, 400)
    with request.app.state.db.writing() as conn:
        users = Users(conn)
        if users.by_name(username):
            return system_page(request, f"There is already a user {username}.", 400)
        new_id = users.add(username, security.hash_password(password), role)
        System(conn).log(user["user_id"], "add", "user", new_id, f"{username} ({role})")
    return RedirectResponse("/admin/system?done=user#users", 303)


def _target(conn, user_id):
    row = next((u for u in Users(conn).all() if u["user_id"] == user_id), None)
    if row is None:
        raise HTTPException(404)
    return row


@router.post("/users/{user_id}/active", name="switch user")
def switch_user(request: Request, user_id: int, active: bool = Form(...), user=Depends(admin_form)):
    with request.app.state.db.writing() as conn:
        target, users = _target(conn, user_id), Users(conn)
        last_admin = target["role"] == "admin" and target["is_active"] and users.active_admins() == 1
        if not active and last_admin:
            raise HTTPException(400, "This is the last admin. Make another admin first.")
        users.set_active(user_id, active)
        System(conn).log(user["user_id"], "switch on" if active else "switch off", "user", user_id, target["username"])
    return RedirectResponse("/admin/system?done=user#users", 303)


@router.post("/users/{user_id}/password", name="new password")
def new_password(request: Request, user_id: int, password: str = Form(..., max_length=200), user=Depends(admin_form)):
    with request.app.state.db.reading() as conn:
        target = _target(conn, user_id)
    problem = security.password_problem(password, target["username"])
    if problem:
        return system_page(request, problem, 400)
    with request.app.state.db.writing() as conn:
        Users(conn).set_password(user_id, security.hash_password(password))
        System(conn).log(user["user_id"], "new password", "user", user_id, target["username"])
    return RedirectResponse("/admin/system?done=password#users", 303)

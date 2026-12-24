export function computeAvatarInitials(
  fullName?: string | null,
  displayName?: string | null,
  email?: string | null,
): string {
  const preferredName = (displayName ?? '').trim() || (fullName ?? '').trim();
  if (preferredName) {
    const parts = preferredName.split(/\s+/).filter(Boolean);
    if (parts.length >= 2) {
      return `${parts[0][0]}${parts[parts.length - 1][0]}`.toUpperCase();
    }
    if (parts.length === 1 && parts[0].length > 0) {
      return parts[0][0].toUpperCase();
    }
  }
  const cleanEmail = (email ?? '').trim();
  if (cleanEmail.length > 0) {
    return cleanEmail[0].toUpperCase();
  }
  return 'U';
}

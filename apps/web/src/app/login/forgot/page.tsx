import { PasswordResetView } from "@/features/password-reset-view";

export const metadata = {
  title: "Reset password",
};

export default async function ForgotPasswordPage({
  searchParams,
}: {
  searchParams: Promise<{ email?: string | string[] }>;
}) {
  const { email } = await searchParams;
  const initialEmail = Array.isArray(email) ? email[0] : email;
  return <PasswordResetView initialEmail={initialEmail ?? ""} />;
}
